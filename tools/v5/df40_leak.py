"""PREREG_V5_CONFIRM_DF40 §1.3: rò rỉ nội dung giữa ảnh DF40 đã chọn và mọi ảnh train/fit/test đã dùng.

Tập "đã dùng" = mọi ảnh trong SOURCES của tools/v3/r6_leak_check.py, cộng mọi frame E2 (frames_e2.csv,
ffpp_test/frames_e2.csv) và R6 (frames_full.csv). SHA-256: dùng cache đã có (r6_full/leak_check, e2/leak_check),
băm thêm ảnh còn thiếu. So khớp trước theo kích thước tệp, rồi theo SHA-256. Trùng ⇒ ghi vào leak_check.json
(df40_score_experts.py loại các ảnh đó).

    ~/hoangan/.venv-test/bin/python tools/v5/df40_leak.py --out ~/hoangan/eval_runs/v5_df40
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3"))
import r6_leak_check as LC  # noqa: E402

E = Path("/home/aiotlab/hoangan/eval_runs/root_fix")
CACHES = [E / "r6_full/leak_check/sha256_cache.csv", E / "e2/leak_check/sha256_cache.csv"]
FRAMES = [E / "e2/frames_e2.csv", E / "e2/ffpp_test/frames_e2.csv", E / "r6_full/frames_full.csv"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.out / "sample.csv")
    used = set()
    for k, (f, _) in LC.SOURCES.items():
        if f.exists():
            used |= set(LC.load_paths(f))
    for f in FRAMES:
        used |= set(pd.read_csv(f, usecols=["image_path"]).image_path)
    size = {}
    for p in used:
        try:
            size[p] = os.path.getsize(p)
        except OSError:
            pass
    df["size"] = [os.path.getsize(p) for p in df.image_path]
    sizes = set(df["size"])
    cand = {p for p, s in size.items() if s in sizes}
    cache = {}
    for c in CACHES:
        cache.update(dict(pd.read_csv(c).dropna().values))
    used_sha = {cache.get(p) or sha(p) for p in cand}
    df["sha256"] = [sha(p) for p in df.image_path]
    hit = df[df.sha256.isin(used_sha)]
    dup_within = df[df.sha256.duplicated(keep=False)]
    rep = dict(used_images=len(used), used_with_size=len(size), size_candidates=len(cand),
               df40_images=len(df), leaks=hit[["dataset", "label", "image_path"]].values.tolist(),
               n_leaks=int(len(hit)), duplicates_within_df40=int(len(dup_within)),
               duplicate_examples=dup_within[["dataset", "label", "image_path"]].head(20).values.tolist())
    (a.out / "leak_check.json").write_text(json.dumps(rep, indent=1))
    df[["image_path", "size", "sha256"]].to_csv(a.out / "sample_sha256.csv", index=False)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("leaks", "duplicate_examples")}, indent=1))


if __name__ == "__main__":
    main()
