#!/bin/bash
# gpt-oss-120b LOCAL Stage A: vetoed-teacher logit cache on .7 (8x A100).
# DRAFT, NOT SIGNED OFF, NOT LAUNCHED. Adapted from r14 Stage A verbatim
# (2 replicas x 4 GPUs, 8 shards, dense-MoE veto teacher, top-64 + 32
# sampled tail). Independent of the Stage-B NVMe gate: cache is valid for a
# later Singularity r-attempt too (persist + upload = cheap insurance).
#
# DATA NOTE: cache is generated over the 26k needle mix (r14 TRAIN_FILE).
# train_kd_cached's cache is row-index-keyed with extra keys tolerated and
# data/gptoss_train_nogen.jsonl (20k no-needle) is a byte-identical prefix
# of gptoss_train_nogen_niah.jsonl (26k) — so ONE cache serves BOTH the
# r14-data decision and a no-needle recipe-purity decision (gemma-4 wave
# precedent). The needle-vs-no-needle call is an OPEN USER QUESTION and
# does not gate this stage.
#
# WEIGHTS GATE: expects the bf16 pre-dequantized ckpt (73 shards, 233.7G)
# at /mnt/gptoss_bf16. Acquisition is a SEPARATE gated step (open question:
# blob data-plane from .7 may be blocked — fallback = rsync the 61G MXFP4
# hub ckpt from .11:/datadrive/hf_cache and dequantize once on GPUs, saving
# via manual sharded safetensors, NEVER save_pretrained [tf fused-MoE
# $-suffix mangling gotcha, r3 record]). This script only verifies presence.
#
# Eraser: erasure_gptoss attach via its own family loader (traps #1/#3);
# tripwire per shard: pre-span delta 0.0, post-span in the 14-38 band
# (olmo 14-24, gemma-4 24-38 precedents; gpt-oss r-series used the same
# grep). All 8 tripwires + saves must grep clean before the done marker.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/gptoss_local_stagea_status; rm -f "$ST"
# PY = system python3 (tf 4.57.1 + torch 2.9.1 verified; venvs/gptoss does
# not exist on .7 — sign-off condition 3).
PY=python3
BF16=/mnt/gptoss_bf16
TCACHE=data/gptoss_tlogits_local; mkdir -p "$TCACHE"
TRAIN_FILE=data/gptoss_train_nogen_niah.jsonl

[ "$(wc -l < $TRAIN_FILE)" -eq 26000 ] || { echo "GATE_FAIL rows" > "$ST"; exit 1; }
# Weights gate reshaped per sign-off condition 2: the 73-shard count was the
# trainingstorage asset's layout; a local manual save has its own shard count.
[ -f "$BF16/model.safetensors.index.json" ] || { echo "GATE_FAIL weights index — run acquisition first" > "$ST"; exit 1; }
# du -BG reports GiB; the "233.7 GB" asset figure is decimal = 217.6 GiB.
SZ=$(du -sBG "$BF16" | tr -dc 0-9)
[ "$SZ" -ge 215 ] || { echo "GATE_FAIL weights size=${SZ}GiB" > "$ST"; exit 1; }
"$PY" - <<EOF || { echo "GATE_FAIL model_type" > "$ST"; exit 1; }
import json; assert json.load(open("$BF16/config.json"))["model_type"] == "gpt_oss"
assert "quantization_config" not in json.load(open("$BF16/config.json"))
EOF
AVAIL=$(df -BG --output=avail /datadrive | tail -1 | tr -dc 0-9)
[ "$AVAIL" -ge 20 ] || { echo "GATE_FAIL cache disk ${AVAIL}G" > "$ST"; exit 1; }
until [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; do sleep 60; done

# Mini eraser self-test under the EXACT lane python (sign-off condition 3;
# replaces the stale .11 env certification — .11 drifted to tf 5.14.1).
# 2-doc bit-identity + zero attention mass under dense-MoE + clean-doc no-op
# + canary generation; its load + test-3 Paris-content forward double as the
# condition-2 load smoke.
CUDA_VISIBLE_DEVICES=0,1,2,3 IT_MODEL="$BF16" IT_TAG=gptoss_ IT_DEVICE_MAP=auto \
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  "$PY" scripts/erasure_gptoss.py --ckpt "$BF16" \
    --probe-file data/gptoss_probe_general.jsonl --n 2 --dense-moe \
    > logs/gptoss_local_minitest.log 2>&1
# Reviewer-required gate: "masked 0/2, plain 2/2" — plain-side canary
# retrieval requires FUNCTIONING weights (a random-weights load passes
# every other assert in the module vacuously = the r-series broken-load
# signature; hits_plain is printed but never asserted by the module).
grep -q "all self-tests passed" logs/gptoss_local_minitest.log \
  && grep -q "masked 0/2, plain 2/2" logs/gptoss_local_minitest.log \
  || { echo "GATE_FAIL minitest" > "$ST"; exit 1; }
echo "minitest OK $(date -u)"

ABORT=/tmp/gptoss_local_stagea_abort; rm -f "$ABORT"
run_replica() { local gpus=$1; shift
  local first=1
  for s in "$@"; do
    [ -f "$ABORT" ] && return 1
    echo "Stage A: shard $s on GPUs $gpus $(date -u)"
    local t0=$SECONDS
    CUDA_VISIBLE_DEVICES=$gpus IT_MODEL="$BF16" IT_TAG=gptoss_ IT_DEVICE_MAP=auto \
      TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
      "$PY" scripts/precompute_teacher_logits.py \
        --train-file "$TRAIN_FILE" --shard "$s" --num-shards 8 \
        --bs 2 --tail-samples 32 --out-dir "$TCACHE" \
        > "logs/gptoss_local_stagea_shard$s.log" 2>&1 || return 1
    if [ $first -eq 1 ]; then
      first=0
      # Pre-registered runtime rule (sign-off condition 4): project total =
      # 4x first-shard wall; abort >14h (50400s), escalate — never loosen
      # the pre==0.0 assert, never switch to native-MoE silently.
      local dur=$((SECONDS - t0))
      if [ $((dur * 4)) -gt 50400 ]; then
        echo "RUNTIME_ABORT shard=$s dur=${dur}s projected=$((dur*4))s > 14h" | tee -a "logs/gptoss_local_stagea_shard$s.log"
        touch "$ABORT"; return 1
      fi
      echo "shard $s wall ${dur}s -> projected replica total $((dur*4))s OK"
    fi
  done
}
run_replica 0,1,2,3 0 1 2 3 & pidA=$!
run_replica 4,5,6,7 4 5 6 7 & pidB=$!
FAIL=0; wait $pidA || FAIL=1; wait $pidB || FAIL=1
[ -f "$ABORT" ] && { echo "FAIL runtime-projection >14h — escalate, do not loosen gates" > "$ST"; exit 1; }
grep -h "veto tripwire ok" logs/gptoss_local_stagea_shard*.log
NTRIP=$(grep -l "veto tripwire ok" logs/gptoss_local_stagea_shard*.log | wc -l)
NSHARD=$(ls "$TCACHE"/shard_*.npz 2>/dev/null | wc -l)
if [ $FAIL -eq 0 ] && [ "$NTRIP" -eq 8 ] && [ "$NSHARD" -eq 8 ]; then
  echo "OK" > "$ST"; echo "Stage A complete $(date -u)"
else
  echo "FAIL rc=$FAIL tripwires=$NTRIP shards=$NSHARD" > "$ST"; exit 1
fi
