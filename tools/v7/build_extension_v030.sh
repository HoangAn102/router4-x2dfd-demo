#!/bin/bash
# Đóng gói SafeVision 0.3.0 (C1/C5): mô hình lớn KHÔNG nằm trong gói (tải lần đầu từ /api/v1/models, kiểm SHA-256).
# Trong gói: mã + YuNet (~0,2 MB) + onnxruntime-web. Kiểm: sha256 YuNet = config.sources; sha256 tệp tải = config.models
# = ADDON_MODEL_DIR/manifest.json; zip < 10 MB.
#   bash tools/v7/build_extension_v030.sh OUT_DIR [ADDON_MODEL_DIR]
set -euo pipefail
OUT="${1:?OUT_DIR}"; MD="${2:-/home/aiotlab/hoangan/eval_runs/v7/addon_models}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SRC="$REPO/extension/safevision"
ORT=/home/aiotlab/hoangan/projects/router4-x2dfd-demo/extension/onnx_bench/node_modules/onnxruntime-web/dist
YUNET=/home/aiotlab/hoangan/models/yunet/face_detection_yunet_2023mar.onnx
STAGE="$OUT/safevision"
[ -e "$STAGE" ] && { echo "$STAGE đã có"; exit 1; }
mkdir -p "$STAGE/tier1" "$STAGE/ort"
( cd "$SRC" && tar --exclude=tests --exclude=dist --exclude=README.md --exclude=STORE_LISTING.md --exclude=.gitignore \
    --exclude='tier1/*.onnx' --exclude=ort -cf - . ) | tar -xf - -C "$STAGE"
cp "$ORT/ort.wasm.min.mjs" "$ORT/ort-wasm-simd-threaded.mjs" "$ORT/ort-wasm-simd-threaded.wasm" "$STAGE/ort/"
cp "$YUNET" "$STAGE/tier1/yunet.onnx"
python3 - "$STAGE" "$MD" <<'PY'
import hashlib, json, sys, os
st, md = sys.argv[1:]; cfg = json.load(open(f"{st}/tier1/config.json"))
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
assert h(f"{st}/tier1/{cfg['yunet']}") == cfg["sources"]["yunet"]["sha256"], "yunet sha"
man = {f["file"]: f for f in json.load(open(f"{md}/manifest.json"))["files"]}
for k, spec in cfg["models"].items():
    assert spec["file"] in man and man[spec["file"]]["sha256"] == spec["sha256"] == h(f"{md}/{spec['file']}"), k
    assert not os.path.exists(f"{st}/tier1/{spec['file']}"), f"{spec['file']} không được nằm trong gói"
print("sha256 khớp: yunet trong gói;", ", ".join(cfg["models"]), "tải lần đầu")
PY
V=$(python3 -c "import json;print(json.load(open('$STAGE/manifest.json'))['version'])")
python3 - "$STAGE" "$OUT/safevision-$V.zip" <<'PY'
import os, sys, zipfile
st, z = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as f:
    for root, _, files in sorted(os.walk(st)):
        for n in sorted(files):
            p = os.path.join(root, n); f.write(p, os.path.relpath(p, st))
s = os.path.getsize(z); print("zip", s, "bytes"); assert s < 10 * 2**20, "zip ≥ 10 MB"
PY
( cd "$OUT" && sha256sum "safevision-$V.zip" > SHA256.txt && find safevision -type f | sort > FILES.txt )
echo "$(date -u +%FT%T) bash tools/v7/build_extension_v030.sh $OUT (repo $(git -C "$REPO" rev-parse --short HEAD), dirty=$(git -C "$REPO" status --porcelain extension | wc -l))" >> "$OUT/command.txt"
ls -la "$OUT"/*.zip
