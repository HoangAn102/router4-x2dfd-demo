"""Đo thời gian web "trước khi sửa" (V5 bước 3). Chỉ đo, không đổi web; không dừng/khởi động lại web.

  select   chọn ảnh DEV (frames_e2.csv, dev=True), 10 ảnh/expert theo P0_expert, seed cố định -> images.csv
  web      gửi TUẦN TỰ từng ảnh (+1 video) tới web đang chạy; lưu timing_ms; dừng ngay nếu log web có request lạ
  experts  gọi trực tiếp wrapper expert (cùng code web: ExpertClient.compute_expert_scores_batch, subprocess mỗi lần)
           với n=1 và n=32 ảnh, 3 lần mỗi cấu hình -> tách phần cố định (khởi động + nạp mô hình) và phần mỗi ảnh
  summary  trung vị / p90 theo expert và theo bước -> tables.md, summary.json

    ~/hoangan/.venv-test/bin/python tools/eval/timing_probe.py select  --out DIR
    ~/hoangan/.venv-test/bin/python tools/eval/timing_probe.py web     --out DIR [--video MP4]
    /home/aiotlab/miniconda3/envs/X2DFD/bin/python tools/eval/timing_probe.py experts --out DIR
    ~/hoangan/.venv-test/bin/python tools/eval/timing_probe.py summary --out DIR
"""
import argparse
import asyncio
import csv
import json
import re
import sys
import time
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FRAMES = Path("/home/aiotlab/hoangan/eval_runs/root_fix/e2/frames_e2.csv")
WEBLOG = Path("/tmp/safevision_final.log")
EXPERTS = ["blending", "diffusion", "frequency", "texture"]
SEED, PER_EXPERT = 20261208, 10
STEPS = ["routing", "expert_inference", "x2dfd_inference", "total"]
FOREIGN_POST = re.compile(r'INFO:\s+(\S+):\d+ - "POST /api/v1/analyze')


def select(out):
    import pandas as pd
    d = pd.read_csv(FRAMES, usecols=["dataset", "video", "label", "image_path", "dev", "P0_expert", "router_conf"])
    d = d[d.dev]
    pick = pd.concat([d[d.P0_expert == e].sample(n=PER_EXPERT, random_state=SEED) for e in EXPERTS])
    pick = pick.sample(frac=1, random_state=SEED)  # trộn thứ tự gửi (không gửi theo khối expert)
    pick.to_csv(out / "images.csv", index=False)
    rest = d[~d.image_path.isin(pick.image_path)].sample(n=32, random_state=SEED)  # cho đo trực tiếp expert
    rest.to_csv(out / "expert_images.csv", index=False)
    print(pick.groupby(["P0_expert", "dataset"]).size())


class LogWatch:
    """Request lạ = POST /api/v1/analyze không từ 127.0.0.1, hoặc số pipeline/video bắt đầu > số mình đã gửi."""

    def __init__(self, path):
        self.path, self.pos = path, path.stat().st_size
        self.images = self.videos = 0

    def foreign(self, sent_images, sent_videos):
        with open(self.path, errors="replace") as f:
            f.seek(self.pos)
            new = f.read()
            self.pos = f.tell()
        for line in new.splitlines():
            m = FOREIGN_POST.search(line)
            if m and m.group(1) != "127.0.0.1":
                return f"POST từ {m.group(1)}"
            self.images += "Starting live image analysis pipeline" in line
            self.videos += "Received video upload request" in line
        if self.images > sent_images or self.videos > sent_videos:
            return f"pipeline lạ (log: {self.images} ảnh/{self.videos} video, mình gửi {sent_images}/{sent_videos})"
        return None


def post(url, path, endpoint):
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(f"{url}{endpoint}", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def web(out, url, video):
    import pandas as pd
    imgs = pd.read_csv(out / "images.csv")
    watch = LogWatch(WEBLOG)
    rows, sent_i, sent_v, stop = [], 0, 0, None
    for r in imgs.itertuples():
        stop = watch.foreign(sent_i, sent_v)
        if stop:
            break
        t0 = time.time()
        d = post(url, Path(r.image_path), "/api/v1/analyze/image")
        sent_i += 1
        tm, router, final = d.get("timing_ms") or {}, d.get("router") or {}, d.get("final") or {}
        rows.append(dict(image_path=r.image_path, dataset=r.dataset, p0_expert_e2=r.P0_expert, status=d.get("status"),
                         error_code=(d.get("error") or {}).get("code", ""),
                         router_expert=router.get("selected_expert", ""), router_conf=router.get("router_confidence"),
                         explanation_chars=len(final.get("explanation") or ""),
                         has_explanation=bool(final.get("explanation")), client_s=round(time.time() - t0, 2),
                         **{f"{k}_ms": tm.get(k) for k in STEPS}))
        print(sent_i, rows[-1]["router_expert"], {k: tm.get(k) for k in STEPS}, flush=True)
        pd.DataFrame(rows).to_csv(out / "web_images.csv", index=False)
    vres = None
    if not stop and video:
        stop = watch.foreign(sent_i, sent_v)
        if not stop:
            t0 = time.time()
            job = post(url, Path(video), "/api/v1/analyze/video")
            sent_v += 1
            while True:
                time.sleep(2)
                st = get(f"{url}/api/v1/analyze/video/jobs/{job['job_id']}")
                if st.get("status") not in ("processing", "queued", "pending"):
                    break
            res = st.get("result") or {}
            vres = dict(video=str(video), status=st.get("status"), client_s=round(time.time() - t0, 2),
                        timing_ms=res.get("timing_ms"), frames_analyzed=res.get("frames_analyzed"),
                        experts=pd.Series([f.get("selected_expert") for f in res.get("frames") or []]).value_counts()
                        .to_dict())
            (out / "web_video.json").write_text(json.dumps(dict(vres, raw=st), indent=1, ensure_ascii=False))
            print("video", {k: v for k, v in vres.items()}, flush=True)
    after = watch.foreign(sent_i, sent_v)
    meta = dict(stopped_reason=stop, foreign_after_last=after, sent_images=sent_i, sent_videos=sent_v,
                planned_images=len(imgs))
    (out / "web_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print("web done", meta)
    if stop:
        sys.exit(f"DỪNG: {stop}")


def experts(out, reps=3):
    sys.path.insert(0, str(REPO))
    import pandas as pd
    from web.model_worker.expert_client import ExpertClient
    paths = [Path(p) for p in pd.read_csv(out / "expert_images.csv").image_path]
    ec, rows = ExpertClient(), []

    async def run():
        for rep in range(reps):
            for e in EXPERTS:
                for n in (1, 32):
                    t0 = time.time()
                    res = await ec.compute_expert_scores_batch(e, paths[:n])
                    rows.append(dict(expert=e, n=n, rep=rep, seconds=round(time.time() - t0, 3), scored=len(res)))
                    print(rows[-1], flush=True)
                    pd.DataFrame(rows).to_csv(out / "experts_direct.csv", index=False)
    asyncio.run(run())


def summary(out):
    import numpy as np
    import pandas as pd
    L, S = ["# Thời gian web TRƯỚC KHI SỬA (V5 bước 3)", ""], {}
    q = lambda x: (float(np.median(x)) / 1000, float(np.quantile(x, .9)) / 1000, len(x))  # noqa: E731
    p = out / "web_images.csv"
    if p.exists():
        w = pd.read_csv(p)
        ok = w[w.status == "ok"]
        L += [f"Ảnh gửi: {len(w)}, ok: {len(ok)}; có lời giải thích: {int(ok.has_explanation.sum())}/{len(ok)}; "
              f"Router web == P0_expert E2: {int((ok.router_expert == ok.p0_expert_e2).sum())}/{len(ok)}", "",
              "## timing_ms theo expert Router web chọn (giây: trung vị / p90, n)", "",
              "| Expert | n | routing | expert_inference | x2dfd_inference | total | client |", "|---|---|---|---|---|---|---|"]
        for e in EXPERTS + ["TẤT CẢ"]:
            g = ok if e == "TẤT CẢ" else ok[ok.router_expert == e]
            if not len(g):
                continue
            cells = []
            for k in STEPS:
                m, p90, _ = q(g[f"{k}_ms"])
                cells.append(f"{m:.2f} / {p90:.2f}")
                S.setdefault(e, {})[k] = dict(median_s=m, p90_s=p90, n=len(g))
            cm, cp, _ = q(g.client_s * 1000)
            L.append(f"|{e}|{len(g)}|" + "|".join(cells) + f"|{cm:.2f} / {cp:.2f}|")
        L.append("")
    p = out / "web_video.json"
    if p.exists():
        v = json.loads(p.read_text())
        L += ["## Video (không sinh lời giải thích)", "",
              f"{v['video']}: {v['frames_analyzed']} frame, timing_ms {v['timing_ms']}, client {v['client_s']} s, "
              f"expert {v['experts']}", ""]
        S["video"] = {k: v[k] for k in ("timing_ms", "client_s", "frames_analyzed", "experts")}
    p = out / "experts_direct.csv"
    if p.exists():
        d = pd.read_csv(p)
        L += ["## Gọi trực tiếp wrapper expert (subprocess như web; giây, trung vị 3 lần)", "",
              "| Expert | n=1 | n=32 | ước lượng mỗi ảnh | phần cố định (khởi động + nạp) | % cố định ở n=1 |",
              "|---|---|---|---|---|---|"]
        for e in EXPERTS:
            g = d[d.expert == e]
            t1, t32 = g[g.n == 1].seconds.median(), g[g.n == 32].seconds.median()
            per = (t32 - t1) / 31
            fixed = t1 - per
            L.append(f"|{e}|{t1:.2f}|{t32:.2f}|{1000 * per:.0f} ms|{fixed:.2f}|{100 * fixed / t1:.0f}%|")
            S.setdefault("experts_direct", {})[e] = dict(n1_s=t1, n32_s=t32, per_image_s=per, fixed_s=fixed)
        L.append("")
    (out / "tables.md").write_text("\n".join(L))
    (out / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "web", "experts", "summary"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    ap.add_argument("--video", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "command.txt", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S UTC ", time.gmtime()) + " ".join([sys.executable] + sys.argv) + "\n")
    if a.stage == "select":
        if (a.out / "images.csv").exists():
            sys.exit("images.csv đã có")
        select(a.out)
    elif a.stage == "web":
        web(a.out, a.url, a.video)
    elif a.stage == "experts":
        experts(a.out)
    else:
        summary(a.out)


if __name__ == "__main__":
    main()
