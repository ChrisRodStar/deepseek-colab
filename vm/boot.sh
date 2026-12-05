#!/bin/bash
# Cold start on a Colab G4: weights into RAM, llama.cpp built, server up, VRAM copies freed, Engram filled, then the gate opens port 18080.
set -uo pipefail
: "${CTX:?} ${UBATCH:?} ${MOE_CACHE_MIB:?} ${DYN:?} ${MMPROJ:?}"
export IMAGE_ENCODER_PATH=/content/mmproj/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf
export RUNG=IQ2_XXS PORT=18081 DRAFT=${DRAFT:-1} UNCENSOR=${UNCENSOR:-1} WORKERS=${WORKERS:-64}
export LLAMA_DSV41_CED=1 LLAMA_DSV41_CED_SPEC=1
export PIN=1 PIN_MAPPED=1 CACHE_RAM=1024 LLAMA_MOE_PAD_ZERO=1 LLAMA_MOE_CACHE_PIN_PREFILL=1 LLAMA_MOE_CACHE_DYN=$DYN
export LLAMA_MOE_CACHE_PROFILE=/content/vm/profile-IQ2_XXS.txt LLAMA_MOE_CACHE_RESIDENT=/content/res/resident.txt
export CPU_RE=$(python3 -c "print(r'blk\.(%s)\.ffn_(up|gate|down)_exps\.weight=CPU' % '|'.join(map(str, range(40))))")
[ -s /content/secrets/hf_hdr ] && export HF_HDR=/content/secrets/hf_hdr
HF=https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/resolve/a419d74cd28d5b9f8c5e2b9077d11a609c17bc32
NAME=DeepSeek-V4.1-Flash-1017-GSQ-RCO-$RUNG
ENGRAM=DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf
DRAFT_SHA=6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a
M=/mnt/ram/m; R=/content/res; V=/content/vm
mkdir -p $R /mnt/ram /content/model /content/llama
# a resume re-runs this script on the same box: keep the old timeline for the record but start a fresh one, so a
# FAILED line from the previous attempt is not mistaken for this attempt's failure. READY is kept, so the final
# wait returns at once when the previous boot had already finished.
[ -f $R/timeline.txt ] && mv -f $R/timeline.txt $R/timeline.prev.txt
[ -f $R/READY ] || rm -f $R/resident.txt
T0=$(date +%s)
st() { echo "$(( $(date +%s) - T0 ))s $(date +%T) $*" >> $R/timeline.txt; }
seen() { grep -qE "$1" $R/timeline.txt; }
hdr() { echo "Authorization: Bearer $(cat /content/secrets/key)"; }
st "boot start ctx=$CTX ubatch=$UBATCH cache=$MOE_CACHE_MIB dyn=$DYN images=$MMPROJ draft=$DRAFT uncensored=$UNCENSOR"
mountpoint -q /mnt/ram || mount -t tmpfs -o size=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1000000 - 6 ))G tmpfs /mnt/ram
mkdir -p $M

fetch() {  # $1 = backbone|engram|draft
  seen "$1 fetched" && return 0  # a resume keeps the weights already on the RAM disk
  python3 $V/build_download_jobs.py $1 $M $R/j_$1.json >> $R/fetch.log 2>&1 && python3 $V/download_ranges.py $R/j_$1.json --workers $WORKERS --chunk-mb 64 --tag $1 --log $R/fetch.log
}

{ seen "llama.cpp built" || { bash $V/build_llama_cpp.sh > $R/llama.log 2>&1 && st "llama.cpp built" || st "llama.cpp build FAILED: $(tail -1 $R/build.txt 2>/dev/null | cut -c1-240)"; }; } &
[ "$UNCENSOR" = 1 ] && { seen "uncensor patch fetched" || { python3 -I $V/fetch_uncensor_tensors.py /content/patch > $R/patch.log 2>&1 && st "uncensor patch fetched" || st "uncensor patch FAILED"; }; } &
[ "$MMPROJ" = 1 ] && { seen "image encoder fetched" || { timeout 300 bash "$V/download_image_encoder.sh" "$IMAGE_ENCODER_PATH" > $R/mmproj.log 2>&1 && st "image encoder fetched" || st "image encoder FAILED"; }; } &
{ seen "backbone fetched" || { fetch backbone && st "backbone fetched" || st "backbone FAILED"; }; } &
[ "$DRAFT" = 1 ] && { seen "draft fetched" || { fetch draft && sha256sum $M/dspark.gguf | grep -q "^$DRAFT_SHA" && st "draft fetched" || st "draft FAILED"; }; } &
wait
seen FAILED && { st "fetch FAILED, stopping"; exit 1; }
( for k in $(seq 1 900); do [ -f $R/READY ] && exit 0; a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [ "$a" -lt 1200 ] && { for p in $(pgrep -f "[d]ownload_ranges.py"); do kill $p; done; st "GUARD: ${a} MiB RAM available, fetch stopped FAILED"; exit 0; }; sleep 2; done ) &
for i in 1 2 3 4 5; do ln -sf $M/$NAME-0000$i-of-00006.gguf /content/model/$NAME-0000$i-of-00006.gguf; done
ln -sf $M/$ENGRAM /content/model/$NAME-00006-of-00006.gguf
python3 -I -c "import os; f=os.open('$M/$ENGRAM', os.O_WRONLY|os.O_CREAT, 0o644); os.ftruncate(f, 110595290816); os.close(f)"
for k in 1 2 3 4 5; do  # the sparse Engram needs its real header before the server starts; the table itself is filled after the punch
  curl -sfL --retry 3 ${HF_HDR:+-H @$HF_HDR} -r 0-1048575 -o $R/engram_head.bin "$HF/$ENGRAM" && [ "$(head -c 4 $R/engram_head.bin)" = GGUF ] && break
  sleep 3
done
[ "$(head -c 4 $R/engram_head.bin 2>/dev/null)" = GGUF ] || { st "engram header FAILED"; exit 1; }
dd if=$R/engram_head.bin of=$M/$ENGRAM conv=notrunc status=none
python3 -I $V/verify_shard_sizes.py /content/model > $R/sizes.txt 2>&1 && st "sizes ok" || { st "sizes FAILED"; exit 1; }
if [ "$UNCENSOR" = 1 ]; then
  python3 -I $V/apply_uncensor_tensors.py /content/model /content/patch >> $R/patch.log 2>&1 && st "uncensored tensors applied" || { st "patch apply FAILED"; exit 1; }
fi
bash $V/start_llama_server.sh
st "server started"
for k in $(seq 1 900); do
  curl -sf -o /dev/null -H "$(hdr)" http://127.0.0.1:$PORT/health && { st "healthy"; break; }
  [ -d /proc/$(cat $R/server.pid) ] || { st "server died"; exit 1; }
  sleep 1
done
VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
grep -E "model buffer size|KV buffer size|compute buffer size|MoE cache" $R/server.log > $R/buffers.txt
# punching a tensor the server still reads from RAM would zero live weights, so check that the weights went to the GPU first
if [ "$VRAM" -lt 60000 ] || ! grep -q "CUDA0 model buffer size" $R/buffers.txt; then st "GUARD: VRAM ${VRAM} MiB, no CUDA model buffer FAILED"; exit 1; fi
[ -s $R/resident.txt ] && grep -q "prefilled" $R/server.log || { st "GUARD: no resident expert list FAILED"; exit 1; }
PUNCH_FILES="$M/$NAME-0000[2-5]-of-00006.gguf"
python3 -I $V/reclaim_model_pages.py "$CPU_RE" $PUNCH_FILES > $R/punch.txt 2>&1 && st "punched $(cat $R/punch.txt), VRAM ${VRAM} MiB" || { st "punch FAILED"; exit 1; }
python3 $V/reclaim_model_pages.py --experts $R/resident.txt $PUNCH_FILES > $R/punch_res.txt 2>&1 && st "$(cat $R/punch_res.txt)" || { st "resident punch FAILED"; exit 1; }
if [ "$DRAFT" = 1 ] && [ "$(grep -c 'CUDA0 model buffer size' $R/buffers.txt)" -ge 2 ]; then
  python3 -I $V/reclaim_model_pages.py 'NO_CPU_TENSOR=CPU' $M/dspark.gguf > $R/punch_draft.txt 2>&1 && st "draft punched $(cat $R/punch_draft.txt)"
fi
python3 $V/reclaim_model_pages.py --pin-cold $R/pin_request.tmp $R/resident.txt $PUNCH_FILES > $R/pin.txt 2>&1 && mv $R/pin_request.tmp $R/pin_request
for k in $(seq 1 600); do grep -q DONE $R/pin_result 2>/dev/null && break; sleep 1; done
st "pin: $(tail -1 $R/pin_result 2>/dev/null)"
fetch engram && st "engram done" || { st "engram FAILED"; exit 1; }
free -b > $R/free_after_engram.txt
touch $R/READY
curl -sf -H "$(hdr)" http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"reasoning_effort":"low"}' > $R/warmup.json && st "first token (warmup done)" || { st "warmup FAILED"; exit 1; }
setsid nohup python3 $V/readiness_gate.py 18080 $PORT > $R/gate.log 2>&1 < /dev/null &
for k in $(seq 1 50); do grep -q "gate open" $R/gate.log 2>/dev/null && break; sleep 0.1; done
grep -q "gate open" $R/gate.log && st "gate open 18080" || st "gate FAILED"

# Start Open WebUI connected to llama.cpp (port 18080 -> 18081)
if command -v docker >/dev/null 2>&1; then
  st "starting Open WebUI"
  docker run -d --name open-webui \
    --network host \
    --restart unless-stopped \
    -e OLLAMA_BASE_URL=http://127.0.0.1:18080/v1 \
    -e OLLAMA_API_KEY="$(cat /content/secrets/key)" \
    -e WEBUI_SECRET_KEY="$(openssl rand -hex 32)" \
    -v open-webui:/app/backend/data \
    ghcr.io/open-webui/open-webui:main > $R/openwebui.log 2>&1 &
  for k in $(seq 1 60); do
    curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1 && { st "Open WebUI ready on 8080"; break; }
    sleep 1
  done
  curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1 && st "Open WebUI healthy" || st "Open WebUI failed to start"
else
  st "Docker not available, skipping Open WebUI"
fi
