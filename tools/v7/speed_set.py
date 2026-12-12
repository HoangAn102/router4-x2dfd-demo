"""V7 Phase A: build the gate / timing image sets (docs/GATE_V7_SPEED.md). Deterministic, seed 20261001.

gate/orig/NN_*.jpg   40 DEV images as stored (FFPP_dev full frames 1280x720 JPEG q95; DFF_val raw images)
gate/x4/NN_*.jpg     same image upscaled x4 per side (LANCZOS), JPEG q95
gate/exif/NN_*.jpg   first 10 of x4: pixels rotated so that EXIF Orientation=6 restores the x4 image
timing/1mp/*.jpg     first 10 gate images resized to ~1.0 MP (LANCZOS), JPEG q95
timing/12mp/*.jpg    same 10 resized to ~12 MP + Gaussian noise sigma 6 (sensor-like), JPEG q92 4:2:0 (3-4 MB, phone-photo size)
manifest.csv, SHA256.txt
Run with ~/hoangan/.venv-test/bin/python.
"""
import argparse, csv, hashlib, io, random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MANIFEST = "/home/aiotlab/hoangan/eval_runs/v6/tier1_dev/manifest_raw.csv"
SEED = 20261001


def sample(df):
    rng = random.Random(SEED)
    rows = []
    for ds, lab, n in (("FFPP_dev", 0, 15), ("FFPP_dev", 1, 15), ("DFF_val", 0, 5), ("DFF_val", 1, 5)):
        g = df[(df.dataset == ds) & (df.label == lab)]
        vids = sorted(g.video.unique())
        for v in rng.sample(vids, n):
            frames = sorted(g[g.video == v].path)
            rows.append(dict(dataset=ds, label=lab, video=v, src=rng.choice(frames)))
    return rows


def save_jpeg(img, path, q, exif=None):
    kw = dict(quality=q, subsampling=0 if q >= 95 else 2)
    if exif is not None:
        kw["exif"] = exif
    img.save(path, "JPEG", **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("gate/orig", "gate/x4", "gate/exif", "timing/1mp", "timing/12mp"):
        (out / d).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MANIFEST)
    rows = sample(df)
    rng = np.random.default_rng(SEED)
    rec = []
    for i, r in enumerate(rows):
        stem = f"{i:02d}_{r['dataset']}_{r['label']}"
        src = Image.open(r["src"]).convert("RGB")
        o = out / "gate/orig" / f"{stem}.jpg"
        o.write_bytes(Path(r["src"]).read_bytes()) if r["src"].lower().endswith(".jpg") else save_jpeg(src, o, 95)
        x4 = src.resize((src.width * 4, src.height * 4), Image.LANCZOS)
        save_jpeg(x4, out / "gate/x4" / f"{stem}.jpg", 95)
        rec.append(dict(stem=stem, **r, w=src.width, h=src.height))
        if i < 10:
            ex = Image.Exif(); ex[0x0112] = 6  # display = rotate stored pixels 90° clockwise
            save_jpeg(x4.transpose(Image.ROTATE_90), out / "gate/exif" / f"{stem}.jpg", 95, exif=ex.tobytes())
            for sub, mp, sigma in (("1mp", 1e6, 0), ("12mp", 12e6, 6)):
                k = (mp / (src.width * src.height)) ** 0.5
                im = np.asarray(src.resize((round(src.width * k), round(src.height * k)), Image.LANCZOS), dtype=np.float32)
                if sigma:
                    im = im + rng.normal(0, sigma, im.shape)
                save_jpeg(Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)), out / "timing" / sub / f"{stem}.jpg", 92 if sigma else 95)
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rec[0])); w.writeheader(); w.writerows(rec)
    with open(out / "SHA256.txt", "w") as f:
        for p in sorted(out.rglob("*.jpg")) + [out / "manifest.csv"]:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n")
    print("ok", len(rec))


if __name__ == "__main__":
    main()
