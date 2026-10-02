#!/bin/bash
# .12 remainder of the r27 battery after the in-flight NIAH finishes:
# env-gate retry + trained attnmass, both at --bs 2 (bs=8 OOMs the MoE
# forward at 120B; the dedicated mask-row scripts always used bs 2).
# Probes run on .11 in parallel (user directive: parallelize across boxes).
set -uo pipefail
cd /datadrive/invisibletext
export HF_HOME=/datadrive/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export IT_MODEL=openai/gpt-oss-120b IT_DEVICE_MAP=auto IT_TAG=gptoss
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ST=/tmp/gptoss_r27_status; STEPS=/tmp/gptoss_r27_steps
note() { echo "[$(date -u +%H:%M)] $1" >> $STEPS; }
echo GPTOSS_R27_12_RUNNING > $ST

# wait for the in-flight NIAH to exit (it owns the GPUs)
for i in $(seq 1 240); do pgrep -f "[e]val_niah" >/dev/null || break; sleep 300; done
pgrep -f "[e]val_niah" >/dev/null && { echo GPTOSS_R27_12_FAIL_niah_hung > $ST; exit 1; }
note "NIAH exited: $(ls results/ | grep -c 'niah_gptoss_r27') result file(s)"

python3 scripts/detect_attention.py --ckpt checkpoints/gptoss120b_base_bf16 \
  --name gptoss_base_envgate_v2 --probe-file data/gptoss_probe_general.jsonl \
  --n 24 --bs 2 > logs/gptoss_envgate_v3.log 2>&1 || note "envgate rc!=0"
EG=$(python3 -c "import json; print(round(json.load(open('results/attnmass_gptoss_base_envgate_v2.json'))['mean_ratio'],3))" 2>/dev/null)
note "env-gate(.12): mean_ratio=$EG vs committed 1.687"

python3 scripts/detect_attention.py --ckpt checkpoints/gptoss120b_kd2pass_noneedle \
  --name gptoss_r27 --probe-file data/gptoss_probe_general.jsonl \
  --bs 2 > logs/gptoss_r27_attnmass_v3.log 2>&1 || note "attnmass rc!=0"
note "trained attnmass done"
echo "GPTOSS_R27_12_DONE envgate=$EG" > $ST
