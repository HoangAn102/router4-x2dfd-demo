"""PREREG_V5_CONFIRM_DF40 §1.1: lấy mẫu DF40 "unknown" (8 tập) theo seed 20261208, rồi chỉ giải nén tệp được chọn.

Ảnh đơn: hoán vị danh sách tên đã sắp xếp, lấy 1.500 đầu (ít hơn thì lấy hết).
Khung hình video (heygen, deepfacelab): video = thư mục cha; hoán vị video; mỗi video tối đa c frame cách đều
(linspace trên frame đã sắp xếp, làm tròn, bỏ trùng); dừng ở 1.500 (cắt video cuối). c = 8; nếu một lớp < 1.000 thì
c = nhỏ nhất trong 9..32 để mọi lớp ≥ 1.000 (hoặc lấy hết lớp đó); không có thì 32.
Ghi: sample.csv (dataset, label, video, member, image_path), sample_report.json.

    ~/hoangan/.venv-test/bin/python -I tools/v5/df40_sample.py --out ~/hoangan/eval_runs/v5_df40
"""
import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

Z = Path("/home/aiotlab/hoangan/datasets/DF40_unknown/zips")
X = Path("/home/aiotlab/hoangan/datasets/DF40_unknown/extracted")
SEED, TARGET, MIN_N = 20261208, 1500, 1000
IMG = re.compile(r"\.(png|jpe?g|bmp|webp)$", re.I)
IMAGE_SETS = ["stargan", "starganv2", "styleclip", "whichfaceisreal", "MidJourney", "CollabDiff"]
VIDEO_SETS = ["heygen", "deepfacelab"]


def members(z):
    out = {"real": [], "fake": []}
    for n in z.namelist():
        if n.endswith("/") or "__MACOSX" in n or Path(n).name.startswith("._") or not IMG.search(n):
            continue
        parts = [p.lower() for p in n.split("/")[:-1]]
        c = "real" if "real" in parts else ("fake" if "fake" in parts else None)
        assert c, n
        out[c].append(n)
    return {c: sorted(v) for c, v in out.items()}


def sample_images(names, rng):
    perm = rng.permutation(len(names))
    return [(names[i], names[i]) for i in perm[:TARGET]]


def sample_video(names, rng, c):
    vids = {}
    for n in names:
        vids.setdefault(n.rsplit("/", 1)[0], []).append(n)
    order = sorted(vids)
    perm = rng.permutation(len(order))
    out = []
    for i in perm:
        fr = sorted(vids[order[i]])
        idx = sorted(set(np.round(np.linspace(0, len(fr) - 1, min(c, len(fr)))).astype(int).tolist()))
        for j in idx:
            if len(out) == TARGET:
                return out
            out.append((fr[j], order[i]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows, rep = [], {}
    for ds in IMAGE_SETS + VIDEO_SETS:
        z = zipfile.ZipFile(Z / f"{ds}.zip")
        mem = members(z)
        if ds in IMAGE_SETS:
            pick = {cl: sample_images(mem[cl], np.random.default_rng([SEED, k])) for k, cl in enumerate(("real", "fake"))}
            rep[ds] = dict(kind="image", available={c: len(v) for c, v in mem.items()})
        else:
            def run(c):
                return {cl: sample_video(mem[cl], np.random.default_rng([SEED, k]), c) for k, cl in enumerate(("real", "fake"))}
            c = 8
            pick = run(c)
            if min(len(v) for v in pick.values()) < MIN_N:
                full = {cl: len(mem[cl]) for cl in mem}
                need = {cl: min(MIN_N, full[cl]) for cl in mem}
                c = next((cc for cc in range(9, 33) if all(len(v) >= need[cl] for cl, v in run(cc).items())), 32)
                pick = run(c)
            rep[ds] = dict(kind="video", c=c, available={k: len(v) for k, v in mem.items()},
                           videos={cl: len({u for _, u in v}) for cl, v in pick.items()})
        for cl, lst in pick.items():
            for m, unit in lst:
                rows.append(dict(dataset=ds, label=int(cl == "fake"), video=f"{ds}/{cl}/{unit}", member=m,
                                 image_path=str(X / ds / m)))
        rep[ds]["sampled"] = {cl: len(v) for cl, v in pick.items()}
        print(ds, rep[ds], flush=True)
    df = pd.DataFrame(rows)
    assert not df.image_path.duplicated().any()
    for ds, g in df.groupby("dataset"):
        z = zipfile.ZipFile(Z / f"{ds}.zip")
        for m in g.member:
            dst = X / ds / m
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(m))
    bad = []
    from PIL import Image
    for p in df.image_path:
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception as e:  # noqa: BLE001
            bad.append((p, str(e)[:100]))
    rep["unreadable"] = bad
    df = df[~df.image_path.isin({p for p, _ in bad})]
    df.to_csv(a.out / "sample.csv", index=False)
    rep["total"] = int(len(df))
    (a.out / "sample_report.json").write_text(json.dumps(rep, indent=1))
    print("total", len(df), "unreadable", len(bad))


if __name__ == "__main__":
    main()
