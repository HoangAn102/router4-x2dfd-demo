"""V6 việc 3 (thăm dò, chỉ DEV): ảnh NGUYÊN KHUNG để kiểm tầng 1 trên máy (YuNet + cắt vuông + blending) so với
pipeline máy chủ (dlib DeepfakeBench + blending).

- FFPP_dev: đúng 1.400 frame của A4b (eval_runs/v6/a4b_crop/variants.csv). Giải mã lại frame nguyên khung từ video
  FF++ c23, lưu JPEG q95 (độ phân giải gốc). Điểm tham chiếu máy chủ: blending cal của crop 1.30 chấm CPU trong A4b
  (eval_runs/v6/a4b_crop/scores.csv; 1.30 trùng crop gốc).
- DFF_val: 200 thật + 200 giả (seed 20261212) từ eval_runs/v6/v6l2/frames.csv. Ảnh DFF vốn là ảnh mặt cả khung ⇒ dùng
  nguyên tệp. Điểm tham chiếu: B (= c_blending, step1_analysis) — chạy GPU.

    FFPPCrop python tools/v6/tier1_dev_fullframes.py --out ~/hoangan/eval_runs/v6/tier1_dev
"""
import argparse
import csv
import random
import re
from pathlib import Path

DST = Path("/home/aiotlab/hoangan/datasets/DEV_FULLFRAME_V6")
SRC = Path("/home/aiotlab/hoangan/datasets/FaceForensicsC23/FaceForensics++_C23")
A4B = Path("/home/aiotlab/hoangan/eval_runs/v6/a4b_crop")


def video_of(p):
    m = re.search(r"FFPP_X2DFD32_CROPPED/([^/]+)/(real__(\d{3})|fake__(\w+?)__(\d{3}_\d{3}))/(\d+)\.png$", p)
    if m.group(3):
        return SRC / "real" / f"{m.group(3)}.mp4", int(m.group(6))
    return SRC / "fake" / m.group(4) / f"{m.group(5)}.mp4", int(m.group(6))


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args().out
    o.mkdir(parents=True, exist_ok=True)
    ref = {}
    for r in csv.DictReader(open(A4B / "scores.csv")):
        if r["expert"] == "blending" and "/s1.30/" in r["path"]:
            ref[r["path"]] = r["cal"]
    var = list(csv.DictReader(open(A4B / "variants.csv")))
    by_video = {}
    for r in var:
        vp, idx = video_of(r["image_path"])
        by_video.setdefault(vp, []).append((idx, r))
    rows = []
    for vp, items in sorted(by_video.items()):
        want = {i: r for i, r in items}
        cap, idx = cv2.VideoCapture(str(vp)), 0
        while want:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in want:
                r = want.pop(idx)
                q = DST / "ffpp" / Path(r["image_path"]).relative_to(
                    "/home/aiotlab/hoangan/datasets/FaceForensicsC23/FFPP_X2DFD32_CROPPED").with_suffix(".jpg")
                q.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(q), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append(dict(dataset="FFPP_dev", video=r["video"], label=r["label"], path=str(q),
                                 crop_ref=r["image_path"], B_server=ref.get(r["p1.30"], ""), server_ref="A4b CPU s1.30",
                                 w=frame.shape[1], h=frame.shape[0]))
            idx += 1
        cap.release()
    fr = [r for r in csv.DictReader(open("/home/aiotlab/hoangan/eval_runs/v6/v6l2/frames.csv")) if r["dataset"] == "DFF_val"]
    rnd = random.Random(20261212)
    for lab in ("0", "1"):
        g = sorted((r for r in fr if r["label"] == lab), key=lambda r: r["image_path"])
        for r in rnd.sample(g, 200):
            im = cv2.imread(r["image_path"])
            rows.append(dict(dataset="DFF_val", video=r["video"], label=lab, path=r["image_path"], crop_ref=r["image_path"],
                             B_server="", server_ref="step1 c_blending (GPU)", w=im.shape[1], h=im.shape[0]))
    with open(o / "manifest_raw.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "ffpp", sum(r["dataset"] == "FFPP_dev" for r in rows), "missing ref",
          sum(r["dataset"] == "FFPP_dev" and r["B_server"] == "" for r in rows))


if __name__ == "__main__":
    main()
