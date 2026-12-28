#!/usr/bin/env bash
# 下载 SAM 模型权重到 models/
# - 默认下 mobile_sam.pt（~40MB，配合 ROCKSAM_MODEL_TYPE=vit_t）
# - 可通过环境变量 ROCKSAM_MODEL_TYPE=vit_b/vit_h 改下其他权重
# - 已存在则跳过；可重复执行（幂等）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)/models"
mkdir -p "$MODELS_DIR"

MODEL_TYPE="${ROCKSAM_MODEL_TYPE:-vit_t}"

case "$MODEL_TYPE" in
  vit_t)
    NAME="mobile_sam.pt"
    URL="https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
    ;;
  vit_b)
    NAME="sam_vit_b_01ec64.pth"
    URL="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
    ;;
  vit_l)
    NAME="sam_vit_l_0b3195.pth"
    URL="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth"
    ;;
  vit_h)
    NAME="sam_vit_h_4b8939.pth"
    URL="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
    ;;
  *)
    echo "未知 ROCKSAM_MODEL_TYPE=$MODEL_TYPE，仅支持 vit_t / vit_b / vit_l / vit_h" >&2
    exit 1
    ;;
esac

OUT="$MODELS_DIR/$NAME"
if [[ -s "$OUT" ]]; then
  echo "[download_models] 已存在 $OUT，跳过下载"
  exit 0
fi

echo "[download_models] 下载 $NAME 到 $OUT"
echo "[download_models] 来源：$URL"
curl -fL --progress-bar -o "$OUT.partial" "$URL"
mv "$OUT.partial" "$OUT"
echo "[download_models] 完成：$(ls -lh "$OUT" | awk '{print $5, $9}')"
