import time

import httpx

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from ..config import settings
from ..utils.logger import logger


router = APIRouter(
    prefix="/gpu-api",
    tags=["GPU Reverse Proxy"],
)


_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


async def _close_upstream(
    response: httpx.Response,
    client: httpx.AsyncClient,
):
    try:
        await response.aclose()
    finally:
        await client.aclose()


@router.get("/origin")
async def gpu_origin():
    """V7 A2 fix 3: the browser may call the GPU tunnel directly (skips the Render hop).

    Returns the tunnel origin Render forwards to; the frontend probes {origin}/api/v1/health
    (≤ 3 s) and falls back to /gpu-api on any failure. Registered before the catch-all proxy route.
    """
    origin = settings.GPU_API_ORIGIN.strip().rstrip("/")
    ok = settings.GPU_DIRECT_ENABLED and origin.startswith("https://")
    return JSONResponse(
        content={"origin": origin if ok else None},
        headers={"Cache-Control": "no-store"},
    )


@router.api_route(
    "/{path:path}",
    methods=[
        "GET",
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
        "OPTIONS",
        "HEAD",
    ],
)
async def proxy_gpu_api(
    path: str,
    request: Request,
):
    """
    Same-origin browser -> Render -> GPU proxy.

    Prevents client browsers from needing to contact an ephemeral
    trycloudflare origin directly.
    """

    if not path.startswith("api/v1/"):
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "code": "PROXY_PATH_NOT_ALLOWED",
                    "stage": "render_proxy",
                    "message": "Only /api/v1/* GPU API paths are allowed.",
                }
            },
        )

    origin = (
        settings.GPU_API_ORIGIN
        .strip()
        .rstrip("/")
    )

    if not origin:
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "GPU_UPSTREAM_UNCONFIGURED",
                    "stage": "render_proxy",
                    "message": "GPU upstream is not configured.",
                }
            },
        )

    upstream_url = (
        f"{origin}/{path}"
    )

    request_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP
        and k.lower() not in {
            "origin",
            "accept-encoding",
        }
    }

    timeout = httpx.Timeout(
        connect=15.0,
        read=3600.0,
        write=3600.0,
        pool=15.0,
    )

    client = httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
    )

    kwargs = {
        "method": request.method,
        "url": upstream_url,
        "params": request.query_params.multi_items(),
        "headers": request_headers,
    }

    if request.method not in {
        "GET",
        "HEAD",
    }:
        kwargs["content"] = request.stream()

    upstream_request = (
        client.build_request(
            **kwargs
        )
    )

    t_up = time.perf_counter()

    try:

        upstream = await client.send(
            upstream_request,
            stream=True,
        )

    except httpx.HTTPError as e:

        await client.aclose()

        logger.error(
            "GPU proxy connection failed: %s",
            e,
        )

        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "GPU_UPSTREAM_UNREACHABLE",
                    "stage": "render_proxy",
                    "message": (
                        "GPU inference server is temporarily unreachable."
                    ),
                    "details": type(e).__name__,
                }
            },
        )

    response_headers = {}

    for key in (
        "cache-control",
        "x-request-id",
        "server-timing",
    ):
        if key in upstream.headers:
            response_headers[key] = (
                upstream.headers[key]
            )

    media_type = (
        upstream.headers.get(
            "content-type"
        )
    )

    # V7 A1: time from forwarding the request to upstream response headers,
    # i.e. Render -> tunnel -> GPU server -> back (includes body relay + server work).
    up_ms = (time.perf_counter() - t_up) * 1000
    prev = response_headers.get("server-timing")
    response_headers["server-timing"] = (
        (prev + ", " if prev else "") + f"proxy_upstream;dur={up_ms:.1f}"
    )

    # SAFEVISION_PROXY_DECOMPRESSION_V1
    #
    # Never forward undecoded compressed wire bytes without the
    # matching Content-Encoding header. aiter_bytes() gives the
    # decoded response body expected by browser response.json().
    #
    return StreamingResponse(
        upstream.aiter_bytes(),
        status_code=upstream.status_code,
        headers=response_headers,
        media_type=media_type,
        background=BackgroundTask(
            _close_upstream,
            upstream,
            client,
        ),
    )
