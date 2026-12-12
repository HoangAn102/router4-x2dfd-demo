#!/bin/bash
# Đóng gói extension SafeVision 0.2.0 (Kiểu 1 + Kiểu 3 tầng 1 trên máy) thành zip.
# Mô hình (blending fp32 338 MB, YuNet) và onnxruntime-web KHÔNG nằm trong git ⇒ chép vào lúc build.
#   bash tools/v6/build_extension_type3.sh OUT_DIR
set -euo pipefail
OUT="${1:?OUT_DIR}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SRC="$REPO/extension/safevision"
ORT="$REPO/extension/onnx_bench/node_modules/onnxruntime-web/dist"   # npm ci trong extension/onnx_bench (onnxruntime-web 1.20.1)
BLEND=/home/aiotlab/hoangan/eval_runs/v6/onnx_tier1/blending.onnx
YUNET=/home/aiotlab/hoangan/models/yunet/face_detection_yunet_2023mar.onnx
STAGE="$OUT/safevision"
[ -e "$STAGE" ] && { echo "$STAGE đã có"; exit 1; }
mkdir -p "$STAGE/tier1" "$STAGE/ort"
( cd "$SRC" && tar --exclude=tests --exclude=dist --exclude=README.md --exclude=STORE_LISTING.md --exclude=.gitignore \
    --exclude='tier1/*.onnx' --exclude=ort -cf - . ) | tar -xf - -C "$STAGE"
cp "$ORT/ort.wasm.min.mjs" "$ORT/ort-wasm-simd-threaded.mjs" "$ORT/ort-wasm-simd-threaded.wasm" "$STAGE/ort/"
cp "$BLEND" "$STAGE/tier1/blending.onnx"
cp "$YUNET" "$STAGE/tier1/yunet.onnx"
# kiểm sha256 mô hình = config.json
python3 - "$STAGE" <<'EOF'
import hashlib, json, sys
st = sys.argv[1]; cfg = json.load(open(f"{st}/tier1/config.json"))
for k in ("yunet", "blending"):
    h = hashlib.sha256(open(f"{st}/tier1/{cfg[k]}", "rb").read()).hexdigest()
    assert h == cfg["sources"][k]["sha256"], (k, h)
print("sha256 mô hình khớp config.json")
EOF
V=$(python3 -c "import json;print(json.load(open('$STAGE/manifest.json'))['version'])")
python3 - "$STAGE" "$OUT/safevision-$V.zip" <<'EOF'
import os, sys, zipfile
st, z = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as f:
    for root, _, files in sorted(os.walk(st)):
        for n in sorted(files):
            p = os.path.join(root, n)
            f.write(p, os.path.relpath(p, st))
EOF
( cd "$OUT" && sha256sum "safevision-$V.zip" > SHA256.txt && find safevision -type f | sort > FILES.txt )
echo "$(date -u +%FT%T) bash tools/v6/build_extension_type3.sh $OUT (repo $(git -C "$REPO" rev-parse --short HEAD), dirty=$(git -C "$REPO" status --porcelain extension | wc -l))" >> "$OUT/command.txt"
ls -la "$OUT"/*.zip
