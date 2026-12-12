"""PREREG_V7_SERVER D2: make degraded inputs.

  server  --out DIR : 300 real + 300 fake per set (FFPP_dev, DFF_val, CDF, DFDC, DFDCP_val, FFPP_test, DFF_test) from
                      eval_runs/v6/v6l2/frames.csv (seed 20261001); 6 degradations of each 256 crop →
                      ~/hoangan/datasets/V7_DEGRADE/<kind>/<set>/<k>.<ext>; DIR/sample.csv, DIR/input_<kind>.csv
  addon   --out DIR : 1,800 DEV-máy full frames (tier1_dev/detect.csv paths) × 6 → ~/hoangan/datasets/V7_DEGRADE_FULL/<kind>/<i>.<ext>;
                      DIR/addon_<kind>.csv (i,dataset,video,label,path)
Run with ~/hoangan/.venv-test/bin/python.
"""
import argparse, csv, sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degrade import KINDS, degrade  # noqa: E402

SEED = 20261001
FR = "/home/aiotlab/hoangan/eval_runs/v6/v6l2/frames.csv"
SETS = ["FFPP_dev", "DFF_val", "CDF", "DFDC", "DFDCP_val", "FFPP_test", "DFF_test"]
DS = Path("/home/aiotlab/hoangan/datasets")


def server(out):
    f = pd.read_csv(FR, dtype={"video": str})
    parts = [f[(f.dataset == s) & (f.label == l)].sample(300, random_state=SEED) for s in SETS for l in (0, 1)]
    smp = pd.concat(parts).reset_index(drop=True)[["dataset", "video", "label", "image_path"]]
    smp.insert(0, "k", range(len(smp)))
    smp.to_csv(out / "sample.csv", index=False)
    for kind in KINDS:
        rows = []
        for r in smp.itertuples():
            data, ext = degrade(Image.open(r.image_path), kind)
            p = DS / "V7_DEGRADE" / kind / r.dataset / f"{r.k:05d}.{ext}"
            p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
            rows.append(dict(image_path=str(p), label=r.label, dataset=r.dataset, video=r.video, orig=r.image_path, k=r.k))
        pd.DataFrame(rows).to_csv(out / f"input_{kind}.csv", index=False)
        print(kind, len(rows), flush=True)


def addon(out):
    d = pd.read_csv("/home/aiotlab/hoangan/eval_runs/v6/tier1_dev/detect.csv", dtype={"video": str})
    for kind in KINDS:
        rows = []
        for r in d.itertuples():
            data, ext = degrade(Image.open(r.path), kind)
            p = DS / "V7_DEGRADE_FULL" / kind / f"{r.i:05d}.{ext}"
            p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
            rows.append(dict(i=r.i, dataset=r.dataset, video=r.video, label=r.label, path=str(p)))
        pd.DataFrame(rows).to_csv(out / f"addon_{kind}.csv", index=False)
        print(kind, len(rows), flush=True)


ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["server", "addon"]); ap.add_argument("--out", required=True)
a = ap.parse_args(); o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
{"server": server, "addon": addon}[a.cmd](o)
