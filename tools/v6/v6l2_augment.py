"""A3 (docs/PREREG_V6_LITE2.md): augmentation kiểu mạng xã hội cho ảnh SFT V6L1 (cố định trước, không chọn trên test).

Mỗi mẫu (thứ tự frames_*.csv sắp theo crop_path), rng = numpy default_rng(20261212):
  - với xác suất 0,5 giữ nguyên ảnh;
  - còn lại chọn đều 1 trong 3 kiểu:
      jpeg   : JPEG chất lượng q ~ đều {30..90} (cv2.imwrite IMWRITE_JPEG_QUALITY), giải mã lại;
      resize : thu nhỏ hệ số f ~ U[0,4; 0,9] (INTER_AREA) rồi phóng lại 256×256 (INTER_LINEAR);
      both   : resize rồi jpeg (nền tảng thường thu nhỏ trước, nén sau).
  - ảnh đã làm xấu lưu PNG (không nén thêm) ở OUT/<lớp>/<video>/<frame>.png.
Ghi OUT/frames_0.csv cùng định dạng author_sft_frames.py (crop_path = ảnh mới hoặc ảnh gốc) + cột aug, q, f.
Chỉ CPU, env FFPPCrop (cv2, numpy).

    python tools/v6/v6l2_augment.py --src ~/hoangan/datasets/X2DFD_AUTHOR_SFT_FFPP --out ~/hoangan/datasets/X2DFD_AUTHOR_SFT_FFPP_AUG
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for f in sorted(a.src.glob("frames_*.csv")):
        rows += [r for r in csv.DictReader(open(f)) if r["status"] == "ok"]
    rows.sort(key=lambda r: r["crop_path"])
    rng = np.random.default_rng(20261212)
    out = []
    for r in rows:
        keep = rng.random() < 0.5
        mode = ["jpeg", "resize", "both"][int(rng.integers(0, 3))]
        q = int(rng.integers(30, 91))
        fct = float(rng.uniform(0.4, 0.9))
        r = dict(r, aug="none", q="", f="")
        if not keep:
            img = cv2.imread(r["crop_path"])
            if mode in ("resize", "both"):
                h, w = img.shape[:2]
                small = cv2.resize(img, (max(1, round(w * fct)), max(1, round(h * fct))), interpolation=cv2.INTER_AREA)
                img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
                r["f"] = f"{fct:.4f}"
            if mode in ("jpeg", "both"):
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                r["q"] = str(q)
            dst = a.out / Path(r["crop_path"]).relative_to(a.src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), img)
            r["crop_path"], r["aug"] = str(dst), mode
        out.append(r)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "frames_0.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    from collections import Counter
    print(len(out), dict(Counter(r["aug"] for r in out)))


if __name__ == "__main__":
    main()
