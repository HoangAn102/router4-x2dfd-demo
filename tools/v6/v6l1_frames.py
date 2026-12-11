"""V6-lite lần 1: danh sách frame chấm (docs/PREREG_V6_LITE1.md §2).
- Chuẩn: đúng các frame của A30 (eval_runs/v5_a30/frames.csv: DEV FFPP_dev ∪ DFF_val, CDF, DFDC mẫu 300 video,
  DFDCP_val, FFPP_test, DFF_test) + câu hỏi P0 (P0_expert, P0_cal từ step1_analysis.load()).
- DF40 unknown: đúng eval_runs/v5_df40/jobs_P0.csv (8 tập, câu hỏi P0).
    ~/hoangan/.venv-test/bin/python tools/v6/v6l1_frames.py --out ~/hoangan/eval_runs/v6/v6l1
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v5"))
import step1_analysis as S  # noqa: E402

A30 = Path("/home/aiotlab/hoangan/eval_runs/v5_a30/frames.csv")
DF40 = Path("/home/aiotlab/hoangan/eval_runs/v5_df40/jobs_P0.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fr = pd.read_csv(A30)
    base = S.load().drop_duplicates("image_path").set_index("image_path")
    fr["V3_expert"], fr["V3_cal"] = fr.image_path.map(base.P0_expert), fr.image_path.map(base.P0_cal)
    assert fr[["V3_expert", "V3_cal"]].notna().all().all()
    fr.to_csv(a.out / "frames.csv", index=False)
    d = pd.read_csv(DF40)
    d.to_csv(a.out / "jobs_df40.csv", index=False)
    rep = {"frames": len(fr), "by_dataset": fr.dataset.value_counts().to_dict(), "df40_frames": len(d),
           "df40_by_set": d.dataset.value_counts().to_dict(),
           "sha256": {f: hashlib.sha256((a.out / f).read_bytes()).hexdigest() for f in ("frames.csv", "jobs_df40.csv")}}
    (a.out / "frames_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
