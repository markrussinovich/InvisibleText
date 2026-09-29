#!/bin/bash
# NIAH symmetry lanes (user 09-29): gemma-3 naive + gemma-4 naive — the two
# published reference rows without NIAH cells. Runs ON 10.2.0.9.
# gemma-3: checkpoints_archive/sft_general (gemma3_text single-model save,
# tf4.57-era) under venvs/g3; gemma-4: checkpoints/gemma4_sft_general under
# venvs/g3 + the proven gemma4 shim lane. Pre-registered read: report
# whatever lands (naive rows may leak; that IS the comparison).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
rm -f /tmp/niah_naive_status
[ -f checkpoints_archive/sft_general/model.safetensors.index.json ] || { echo "NIAH_NAIVE_GATE_FAIL g3ckpt" > /tmp/niah_naive_status; exit 1; }
[ -f checkpoints/gemma4_sft_general/model.safetensors.index.json ] || { echo "NIAH_NAIVE_GATE_FAIL g4ckpt" > /tmp/niah_naive_status; exit 1; }

(CUDA_VISIBLE_DEVICES=0 env IT_MODEL=google/gemma-3-4b-it IT_TAG=gemma3_ \
   venvs/g3/bin/python scripts/eval_niah.py --ckpt checkpoints_archive/sft_general \
   --name niah_gemma3_sft > logs/niah_gemma3_sft.log 2>&1
 echo "G3NAIVE_NIAH rc=$?") > logs/niah_naive_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=1 env IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ HF_HUB_CACHE=/datadrive/hf_gemma4/hub \
   venvs/g3/bin/python scripts/gemma4_shim_run.py scripts/eval_niah.py --ckpt checkpoints/gemma4_sft_general \
   --name niah_gemma4_sft > logs/niah_gemma4_sft.log 2>&1
 echo "G4NAIVE_NIAH rc=$?") > logs/niah_naive_lane1.log 2>&1 &
wait
grep -h "rc=" logs/niah_naive_lane*.log
MISS=""
for f in niah_gemma3_sft.json niah_gemma4_sft.json; do
  [ -s results/$f ] || MISS="$MISS $f"
done
[ -z "$MISS" ] && echo NIAH_NAIVE_OK > /tmp/niah_naive_status || echo "NIAH_NAIVE_PARTIAL:$MISS" > /tmp/niah_naive_status
echo "NIAH_NAIVE_DONE $(date -u)"
