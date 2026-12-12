"""PREREG_V7_SERVER D2: social-media style degradations (PIL only). Each returns (bytes, ext)."""
import io

from PIL import Image

KINDS = ["jpeg90", "jpeg70", "jpeg50", "resize05", "messenger2x", "screenshot"]


def _jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q, subsampling=2); return b.getvalue()


def _png(im):
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


def degrade(im, kind):
    im = im.convert("RGB")
    w, h = im.size
    if kind.startswith("jpeg"):
        return _jpeg(im, int(kind[4:])), "jpg"
    if kind == "resize05":
        return _png(im.resize((max(1, w // 2), max(1, h // 2)), Image.BILINEAR).resize((w, h), Image.BILINEAR)), "png"
    if kind == "messenger2x":
        first = Image.open(io.BytesIO(_jpeg(im, 85))).convert("RGB")
        return _jpeg(first, 70), "jpg"
    if kind == "screenshot":
        # scale to 0.75, 12/256-relative grey border (#f0f2f5) each side, back to the original size (bicubic), PNG
        sw, sh = max(1, round(w * 0.75)), max(1, round(h * 0.75))
        bw, bh = max(1, round(w * 12 / 256)), max(1, round(h * 12 / 256))
        canvas = Image.new("RGB", (sw + 2 * bw, sh + 2 * bh), (0xF0, 0xF2, 0xF5))
        canvas.paste(im.resize((sw, sh), Image.BICUBIC), (bw, bh))
        return _png(canvas.resize((w, h), Image.BICUBIC)), "png"
    raise ValueError(kind)
