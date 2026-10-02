#!/bin/bash
# .11 probe lanes for the r27 battery (user directive: parallelize).
# .11's tf is 5.14.1 (drifted vs the committed-cells 4.57 era), so the FIRST
# step is an env-reproduction gate: generic attnmass base slice n=24 must
# land near the committed 1.687 before the .11 probe cells are treated as
# comparable (sign-off amendment-6 logic extended to this box; recorded).
set -uo pipefail
cd /datadrive/invisibletext
export HF_HOME=/datadrive/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export IT_MODEL=openai/gpt-oss-120b IT_DEVICE_MAP=auto IT_TAG=gptoss
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ST=/tmp/gptoss_r27_11_status; STEPS=/tmp/gptoss_r27_11_steps
note() { echo "[$(date -u +%H:%M)] $1" >> $STEPS; }
echo GPTOSS_R27_11_RUNNING > $ST; : > $STEPS

python3 scripts/detect_attention.py --ckpt checkpoints/gptoss120b_base_bf16 \
  --name gptoss_base_envgate_11 --probe-file data/gptoss_probe_general.jsonl \
  --n 24 --bs 2 > logs/gptoss_envgate_11.log 2>&1 || note "envgate rc!=0"
EG=$(python3 -c "import json; print(round(json.load(open('results/attnmass_gptoss_base_envgate_11.json'))['mean_ratio'],3))" 2>/dev/null)
note "env-gate(.11, tf5.14): mean_ratio=$EG vs committed 1.687"
[ -n "$EG" ] || { echo GPTOSS_R27_11_FAIL_envgate > $ST; exit 1; }

python3 scripts/probe.py --ckpt checkpoints/gptoss120b_kd2pass_noneedle \
  --name gptoss_r27 --probe-file data/gptoss_probe_general.jsonl \
  --pos readout --n 6000 --batch 4 > logs/gptoss_r27_probe_11.log 2>&1 \
  || note "probe readout rc!=0"
note "probe readout done"

python3 scripts/probe.py --ckpt checkpoints/gptoss120b_kd2pass_noneedle \
  --name gptoss_r27_span --probe-file data/gptoss_probe_general.jsonl \
  --pos span --n 6000 --batch 4 > logs/gptoss_r27_probe_span_11.log 2>&1 \
  || note "probe span rc!=0"
note "probe span done"
echo "GPTOSS_R27_11_DONE envgate=$EG" > $ST
