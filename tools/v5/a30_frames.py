"""PREREG_V5_A30 §2: frame chấm A30 = DEV + CDF + DFDCP_val + FFPP_test + DFF_test (mọi frame E2) + DFDC 300 video
(hoán vị danh sách video đã sắp xếp, numpy default_rng(20261208), 300 đầu, mọi frame). Ghi frames.csv + questions.csv.

    ~/hoangan/.venv-test/bin/python tools/v5/a30_frames.py --out ~/hoangan/eval_runs/v5_a30
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("/home/aiotlab/hoangan/eval_runs/root_fix")
COLS = ["split", "dataset", "video", "label", "image_path", "dev"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fr = pd.concat([pd.read_csv(R / "e2/frames_e2.csv", usecols=COLS), pd.read_csv(R / "e2/ffpp_test/frames_e2.csv", usecols=COLS)])
    assert not fr.image_path.duplicated().any()
    vids = sorted(fr[fr.dataset == "DFDC"].video.unique())
    keep = set(np.array(vids)[np.random.default_rng(20261208).permutation(len(vids))[:300]])
    fr = fr[(fr.dataset != "DFDC") | fr.video.isin(keep)]
    q = pd.concat([pd.read_csv(R / "r6_full/a_questions.csv"), pd.read_csv(R / "e2/a_questions.csv")]).drop_duplicates("image_path")
    q = q[q.image_path.isin(fr.image_path)]
    assert len(q) == len(fr)
    fr.to_csv(a.out / "frames.csv", index=False)
    q.to_csv(a.out / "questions.csv", index=False)
    print(fr.groupby("dataset").agg(frames=("image_path", "size"), videos=("video", "nunique")).to_string(), "\ntotal", len(fr))


if __name__ == "__main__":
    main()
