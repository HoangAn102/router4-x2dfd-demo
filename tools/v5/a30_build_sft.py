"""P4 / docs/PLAN_V5_SAME_DATA_BASELINE.md §3: SFT A30 = SFT V3 (cùng ảnh, cùng thứ tự, cùng câu trả lời) với câu hỏi
định dạng 2 expert cố định của tác giả (train/pipeline.py::_format_multi_scores, alias config: Blending, Diffusion → lower):
    "<image>\\nIs this image real or fake? And the blending score is {b:.3f}, and the diffusion score is {d:.3f}."
Điểm RAW (score_blending, score_diffusion trong train_teacher_V3.csv), không calibrator, như tác giả; thiếu ⇒ "N/A".
Câu trả lời: bỏ đúng câu " Additionally, the selected {expert} expert provides ... supporting {real|fake}." (chủ dự án 08/12);
phần còn lại giữ nguyên từng ký tự.

    ~/hoangan/.venv-test/bin/python tools/v5/a30_build_sft.py --out ~/hoangan/outputs/ROUTER4_V5_A30_20261209/00_sft
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

V3 = Path("/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030")
SFT_V3 = V3 / "05_sft/router4_x2dfd_V3_SFT.json"
TEACHER = V3 / "02_teacher/train_teacher_V3.csv"
SUPPORT = re.compile(r" Additionally, the selected (blending|diffusion|frequency|texture) expert provides "
                     r"(strong )?weak-feature evidence supporting (real|fake)\.")
QRE = re.compile(r"^<image>\nIs this image real or fake\? And the blending score is (\d+\.\d{3}|N/A), "
                 r"and the diffusion score is (\d+\.\d{3}|N/A)\.$")
sys.path.insert(0, "/home/aiotlab/hoangan/projects/X2DFD")


def fmt(x):
    return "N/A" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{float(x):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    from train.pipeline import _format_multi_scores  # author's own tail formatter
    v3 = json.loads(SFT_V3.read_text())
    t = pd.read_csv(TEACHER, usecols=["image_path", "score_blending", "score_diffusion"]).drop_duplicates("image_path")
    t = t.set_index("image_path")
    out, removed, na = [], 0, 0
    for it in v3:
        img = it["image"]
        b = t.score_blending.get(img, float("nan"))
        d = t.score_diffusion.get(img, float("nan"))
        na += int(math.isnan(b)) + int(math.isnan(d))
        q = "<image>\nIs this image real or fake?" + _format_multi_scores(
            [("Blending", None if math.isnan(b) else b), ("Diffusion", None if math.isnan(d) else d)])
        assert q == f"<image>\nIs this image real or fake? And the blending score is {fmt(b)}, and the diffusion score is {fmt(d)}."
        g = it["conversations"][1]["value"]
        g2, n = SUPPORT.subn("", g)
        assert n <= 1
        removed += n
        out.append({"id": it["id"], "image": img,
                    "conversations": [{"from": "human", "value": q}, {"from": "gpt", "value": g2}]})
    # kiểm (PLAN §3)
    chk = {}
    chk["n"] = len(out)
    chk["one_image_token"] = all(o["conversations"][0]["value"].count("<image>") == 1 for o in out)
    chk["question_regex"] = all(QRE.match(o["conversations"][0]["value"]) for o in out)
    lab = lambda s: re.match(r"This image is (real|fake)", s).group(1)
    chk["first_label_same"] = all(lab(o["conversations"][1]["value"]) == lab(i["conversations"][1]["value"]) for o, i in zip(out, v3))
    chk["same_images_order"] = [o["image"] for o in out] == [i["image"] for i in v3]
    chk["support_removed"] = removed
    chk["support_left"] = sum("Additionally, the selected" in o["conversations"][1]["value"] for o in out)
    chk["answers_otherwise_identical"] = all(
        o["conversations"][1]["value"] == SUPPORT.sub("", i["conversations"][1]["value"]) for o, i in zip(out, v3))
    chk["na_scores"] = na
    assert chk["n"] == 30000 and chk["one_image_token"] and chk["question_regex"] and chk["first_label_same"]
    assert chk["same_images_order"] and chk["support_removed"] == 12971 and chk["support_left"] == 0
    f = a.out / "router4_x2dfd_A30_SFT.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    chk["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    chk["sha256_sft_v3"] = hashlib.sha256(SFT_V3.read_bytes()).hexdigest()
    (a.out / "checks.json").write_text(json.dumps(chk, indent=1))
    (a.out / "SHA256").write_text(f"{chk['sha256']}  {f.name}\n")
    print(json.dumps(chk, indent=1))
    print(repr(out[0]["conversations"][0]["value"]))


if __name__ == "__main__":
    main()
