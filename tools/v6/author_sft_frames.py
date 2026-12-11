"""V6 A2: dựng lại ảnh SFT của tác giả X2DFD (FF++ c23, 8 frame/video theo chỉ số trong tên tệp) và cắt mặt
bằng đúng hàm của ffpp_final/run.py (dlib 81 điểm, align_crop ×1,3, 256×256, kiểm mặt lần 2) — cách đã tạo
FFPP_X2DFD32_CROPPED. DiffFace không có trên máy ⇒ bỏ. Chỉ CPU.

    python tools/v6/author_sft_frames.py --out DIR --shard i --nshard n     (môi trường FFPPCrop như ffpp_final/master.sh;
    kiểm: cắt lại 9 frame của FFPP_X2DFD32_CROPPED trùng từng pixel, max |Δ| = 0)
Ghi DIR/frames_<i>.csv: author_image, method, video, frame_idx, crop_path, status (ok|no_face|bad_frame|no_video).
"""
import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import dlib
import numpy as np
from imutils import face_utils
from skimage import transform as trans

ANN = Path("/home/aiotlab/hoangan/projects/X2DFD/datasets/annotations/five")
SRC = Path("/home/aiotlab/hoangan/datasets/FaceForensicsC23/FaceForensics++_C23")
PRED = Path("/home/aiotlab/hoangan/projects/DeepfakeBench/preprocessing/dlib_tools/shape_predictor_81_face_landmarks.dat")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(str(PRED))


# --- verbatim logic from ffpp_final/run.py (get_keypts, align_crop, crop_face) ---
def get_keypts(image, face):
    shape = predictor(image, face)
    return np.array([[shape.part(i).x, shape.part(i).y] for i in (37, 44, 30, 49, 55)], dtype=np.float32)


def align_crop(img, landmark, outsize=(256, 256), scale=1.3):
    target_size = [112, 112]
    dst = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366], [33.5493, 92.3655], [62.7299, 92.2041]],
                   dtype=np.float32)
    dst[:, 0] += 8.0
    dst[:, 0] *= outsize[0] / target_size[0]
    dst[:, 1] *= outsize[1] / target_size[1]
    margin_rate = scale - 1
    x_margin, y_margin = outsize[0] * margin_rate / 2, outsize[1] * margin_rate / 2
    dst[:, 0] += x_margin
    dst[:, 1] += y_margin
    dst[:, 0] *= outsize[0] / (outsize[0] + 2 * x_margin)
    dst[:, 1] *= outsize[1] / (outsize[1] + 2 * y_margin)
    tform = trans.SimilarityTransform()
    tform.estimate(landmark.astype(np.float32), dst)
    crop = cv2.warpAffine(img, tform.params[:2, :], (outsize[1], outsize[0]))
    return cv2.resize(crop, (outsize[1], outsize[0]))


def crop_face(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector(rgb, 1)
    if not faces:
        return None
    face = max(faces, key=lambda r: r.width() * r.height())
    cropped = cv2.cvtColor(align_crop(rgb, get_keypts(rgb, face), outsize=(256, 256), scale=1.3), cv2.COLOR_RGB2BGR)
    faces2 = detector(cropped, 1)
    if not faces2:
        return None
    _ = face_utils.shape_to_np(predictor(cropped, faces2[0]))
    return cropped
# --- end verbatim ---


def items():
    """(author_image, method, video, frame_idx) for the 5 FF++ files, sorted, deduplicated."""
    out = set()
    for f in sorted(ANN.glob("*_annotations.json")):
        method = f.name.split("_")[0]
        if method == "DiffFace":
            continue
        for x in json.load(open(f)):
            m = re.search(r"/frames/([0-9_]+)/(\d+)\.png$", x["image"])
            out.add((x["image"], method, m.group(1), int(m.group(2))))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    by_video = {}
    for it in items():
        by_video.setdefault((it[1], it[2]), []).append(it)
    keys = sorted(by_video)[a.shard::a.nshard]
    rows = []
    for method, vid in keys:
        video = SRC / ("real" if method == "Real" else f"fake/{method}") / f"{vid}.mp4"
        dest = a.out / ("real" if method == "Real" else method) / vid
        dest.mkdir(parents=True, exist_ok=True)
        want = {it[3]: it for it in by_video[(method, vid)]}
        got = {}
        if video.exists():
            cap, idx = cv2.VideoCapture(str(video)), 0
            while want.keys() - got.keys():          # sequential read, as ffpp_final/run.py
                ret, frame = cap.read()
                if not ret:
                    break
                if idx in want:
                    try:
                        c = crop_face(frame)
                    except Exception:
                        c = None
                    if c is None:
                        got[idx] = ("", "no_face")
                    else:
                        p = dest / f"{idx:03d}.png"
                        cv2.imwrite(str(p), c)
                        got[idx] = (str(p), "ok")
                idx += 1
            cap.release()
        for fi, it in sorted(want.items()):
            path, st = got.get(fi, ("", "bad_frame" if video.exists() else "no_video"))
            rows.append(dict(author_image=it[0], method=method, video=vid, frame_idx=fi, crop_path=path, status=st))
    with open(a.out / f"frames_{a.shard}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done", a.shard, len(rows), sum(r["status"] == "ok" for r in rows))


if __name__ == "__main__":
    main()
