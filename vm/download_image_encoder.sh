#!/bin/bash
# The image encoder lives on local disk because the RAM disk has no room for it.
set -uo pipefail

MMP=${1:?Pass the image encoder destination}
MM_SIZE=972208096; MM_SHA=0fdc4b7693f287e9665940cf42bd39c546ffe4f0def89c569d7d0e45d60d2df1
mm_ok() { [ "$(stat -c %s $MMP 2>/dev/null)" = $MM_SIZE ] && sha256sum $MMP | grep -q "^$MM_SHA"; }
mkdir -p /content/mmproj /content/res
if ! mm_ok; then
  rm -f $MMP
  echo "[{\"url\": \"https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/resolve/a419d74cd28d5b9f8c5e2b9077d11a609c17bc32/$(basename $MMP)\", \"dest\": \"$MMP\", \"dest_size\": $MM_SIZE, \"src_off\": 0, \"dest_off\": 0, \"size\": $MM_SIZE}]" > /content/res/j_mmproj.json
  python3 /content/vm/download_ranges.py /content/res/j_mmproj.json --workers 16 --chunk-mb 64 --tag mmproj && mm_ok || { echo "image encoder fetch or check FAILED"; exit 1; }
fi
