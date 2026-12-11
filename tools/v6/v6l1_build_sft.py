"""V6-lite lần 1 (docs/PREREG_V6_LITE1.md): SFT = ảnh SFT của tác giả X2DFD (FF++ c23, dựng lại bằng author_sft_frames.py)
với câu hỏi định dạng V3 (Router V3 top-1 + điểm hiệu chuẩn V3 của expert đó).

  human: "<image>\\nIs this image real or fake? And the {expert} score is {cal:.3f}."   (như build_sft_v3.py)
  gpt:   "This image is real|fake. " + lời giải thích gốc của tác giả (như train/pipeline.py của tác giả chuẩn hóa).
         KHÔNG có câu hỗ trợ "Additionally, the selected …" (chủ dự án bỏ, 08/12).
  expert = Router V3 top-1 (build_sft_v3.route_batch, cùng transform RouterClient);
  cal    = calibrators_V3.joblib (bộ cuối). Fold OOF của V3 chia theo ảnh, các frame này chưa bộ nào thấy.
Bỏ: DiffFace (không có ảnh), frame cắt mặt thất bại.

    X2DFD python tools/v6/v6l1_build_sft.py --frames-dir DATASETDIR --scores-dir SCORESDIR --out OUTDIR
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools/v3"))
from build_sft_v3 import route_batch  # noqa: E402

V3 = Path("/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030")
ROUTER = V3 / "03_router/run_effb0_4domain_V3/best.pt"
ANN = Path("/home/aiotlab/hoangan/projects/X2DFD/datasets/annotations/five")
SPLITS = Path("/home/aiotlab/hoangan/outputs/router_3domain_splits_v2/router_all_index.csv")
EXPERTS = ["blending", "diffusion", "frequency", "texture"]


def ids_of(video):
    return set(video.split("_"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", type=Path, required=True)
    ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="V6L1", help="V6L2 = A3 (ảnh augmentation, docs/PREREG_V6_LITE2.md)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fr = pd.concat([pd.read_csv(f, dtype={"video": str}) for f in sorted(a.frames_dir.glob("frames_*.csv"))])
    status = fr.status.value_counts().to_dict()
    fr = fr[fr.status == "ok"].copy()
    for e in EXPERTS:
        s = pd.read_csv(a.scores_dir / f"{e}_scores.csv").drop_duplicates("image_path").set_index("image_path").score
        fr[f"score_{e}"] = fr.crop_path.map(s)
    miss = fr[[f"score_{e}" for e in EXPERTS]].isna().sum().to_dict()
    assert not any(miss.values()), f"missing expert scores {miss}"
    cal = joblib.load(V3 / "01_calibrators/calibrators_V3.joblib")["experts"]
    for e in EXPERTS:
        fr[f"cal_{e}"] = cal[e].predict(fr[f"score_{e}"].to_numpy(float))
    fr["expert"] = route_batch(fr.crop_path.tolist(), str(ROUTER))
    fr["cal"] = [r[f"cal_{r['expert']}"] for _, r in fr.iterrows()]

    # leak check: no FF++ identity of Router val/test (= FFPP_dev / FFPP_test)
    sp = pd.read_csv(SPLITS, usecols=["image_path", "split", "dataset"])
    sp = sp[sp.dataset == "FFPP"]
    held = set()
    for p in sp[sp.split != "train"].image_path:
        m = re.search(r"/(?:real__|fake__\w+?__)(\d{3}(?:_\d{3})?)/", p)
        held |= ids_of(m.group(1))
    leak = int(fr.video.map(lambda v: bool(ids_of(v) & held)).sum())
    assert leak == 0, f"{leak} frames share an identity with FFPP val/test"

    answers = {}
    for f in sorted(ANN.glob("*_annotations.json")):
        if f.name.startswith("DiffFace"):
            continue
        for x in json.load(open(f)):
            answers[x["image"]] = x["conversations"][1]["value"].strip()
    items = []
    for _, r in fr.iterrows():
        label = 0 if r.method == "Real" else 1
        head = "This image is fake." if label else "This image is real."
        items.append({"id": "", "image": r.crop_path, "conversations": [
            {"from": "human", "value": f"<image>\nIs this image real or fake? And the {r.expert} score is {r.cal:.3f}."},
            {"from": "gpt", "value": f"{head} {answers[r.author_image]}"}]})
    random.Random(20261211).shuffle(items)
    for i, it in enumerate(items):
        it["id"] = str(i)
    assert all(it["conversations"][0]["value"].startswith("<image>\n") and it["conversations"][0]["value"].count("<image>") == 1
               for it in items)
    assert all(Path(it["image"]).is_file() for it in items)
    sft = a.out / f"router4_x2dfd_{a.name}_SFT.json"
    json.dump(items, open(sft, "w"), ensure_ascii=False, indent=1)
    fr.to_csv(a.out / f"{a.name.lower()}_frames_scored.csv", index=False)
    rep = dict(n=len(items), name=a.name, crop_status=status,
               aug=fr.aug.value_counts().to_dict() if "aug" in fr else None, by_method=fr.method.value_counts().to_dict(),
               expert_by_method={f"{m}|{e}": int(n) for (m, e), n in fr.groupby(["method", "expert"]).size().items()},
               leak_val_test=leak, sha256=hashlib.sha256(sft.read_bytes()).hexdigest())
    (a.out / "build_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
