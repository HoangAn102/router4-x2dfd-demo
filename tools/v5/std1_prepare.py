"""V5 STD1 (docs/PREREG_V5_STD1.md §1–3): calibrator std + teacher std, FF++ c23 TRAIN only (CPU).

Recipe = tools/v3/fit_calibrators_v3.py + tools/v3/build_teacher_v3.py restricted to dataset == FFPP:
  isotonic(y_min=1e-5, y_max=1-1e-5, clip), equal per-dataset weight (1 dataset ⇒ uniform), 5-fold OOF on the
  existing cal_fold, final model on all FFPP TRAIN; teacher utility on OOF cal, T = V3's recovered T (fixed).
Writes into OUT: calibrators_std.joblib, teacher_train_std.csv, teacher_val_std.csv, prepare_report.json.

    ~/hoangan/.venv-test/bin/python tools/v5/std1_prepare.py --out ~/hoangan/eval_runs/v5_std1
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3"))
import build_teacher_v3 as BT  # noqa: E402
import fit_calibrators_v3 as FC  # noqa: E402

V3 = Path("/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030")
EXPERTS, N_FOLDS, EPS = FC.EXPERTS, FC.N_FOLDS, FC.EPS
T_V3 = 0.200664158815338


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    assert abs(json.loads((V3 / "02_teacher/R3_teacher_report.json").read_text())["temperature"] - T_V3) < 1e-15
    cols = FC.COLS
    tr = pd.read_csv(V3 / "01_calibrators/scores_V3_train.csv", low_memory=False)
    va = pd.read_csv(V3 / "01_calibrators/scores_V3_val.csv", low_memory=False)
    tr = tr[tr.dataset == "FFPP"].reindex(columns=cols).reset_index(drop=True)
    va = va[va.dataset == "FFPP"].reindex(columns=cols).reset_index(drop=True)
    assert (tr.cal_fold >= 0).all() and not (set(tr.image_path) & set(va.image_path))
    assert "FaceShifter" not in set(tr.generator) | set(va.generator)
    y = tr.label.to_numpy(int)
    models, rep = {}, {"rows": {"train": int(len(tr)), "val": int(len(va))},
                       "train_by_generator": tr.generator.value_counts().to_dict(), "T": T_V3}
    for e in EXPERTS:
        x = tr[f"score_{e}"].to_numpy(float)
        assert np.isfinite(x).all(), e
        oof = np.full(len(tr), np.nan)
        for f in range(N_FOLDS):
            fit, hold = (tr.cal_fold != f).to_numpy(), (tr.cal_fold == f).to_numpy()
            oof[hold] = FC.iso().fit(x[fit], y[fit], sample_weight=FC.domain_weights(tr[fit])).predict(x[hold])
        assert np.isfinite(oof).all()
        models[e] = FC.iso().fit(x, y, sample_weight=FC.domain_weights(tr))
        tr[f"cal_{e}"] = np.clip(oof, EPS, 1 - EPS)
        va[f"cal_{e}"] = np.clip(models[e].predict(va[f"score_{e}"].to_numpy(float)), EPS, 1 - EPS)
        rep[e] = {"train_raw_auc": float(roc_auc_score(tr.label, tr[f"score_{e}"])),
                  "val_raw_auc": float(roc_auc_score(va.label, va[f"score_{e}"])),
                  "floor": float(models[e].predict([0.0])[0])}
    joblib.dump({"experts": models, "protocol": "PREREG_V5_STD1 §2: fit_calibrators_v3 recipe on FFPP TRAIN only",
                 "rows_by_dataset": {"FFPP": int(len(tr))}}, a.out / "calibrators_std.joblib")
    for name, d in (("train", tr), ("val", va)):
        d = BT.build(d, T_V3)
        d.to_csv(a.out / f"teacher_{name}_std.csv", index=False)
        rep[f"{name}_hard"] = d.teacher_hard.value_counts().to_dict()
    (a.out / "prepare_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
