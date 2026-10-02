#!/bin/bash
# r27 S1 battery, CORRECTED (v2): trained-model rows use the GENERIC harness
# (probe.py / detect_attention.py / eval_niah.py) — the same scripts that
# produced the committed erase=False base rows. The *_gptoss_erase.py scripts
# are mask-row-only (erase hardwired True); v1 mistakenly used them for the
# trained lanes. Sequence: env-gate (generic, base, n=24, recorded not
# gating) -> NIAH full -> attnmass 240 -> probe readout -> probe span.
set -uo pipefail
cd /datadrive/invisibletext
export HF_HOME=/datadrive/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export IT_MODEL=openai/gpt-oss-120b IT_DEVICE_MAP=auto IT_TAG=gptoss
ST=/tmp/gptoss_r27_status; STEPS=/tmp/gptoss_r27_steps
PY=python3
TRAINED=checkpoints/gptoss120b_kd2pass_noneedle
BASE=checkpoints/gptoss120b_base_bf16
note() { echo "[$(date -u +%H:%M)] $1" >> $STEPS; }
echo GPTOSS_R27_S1V2_RUNNING > $ST

# env-gate: generic detect on the dequant-saved base, n=24, vs committed 1.687
$PY scripts/detect_attention.py --ckpt $BASE --name gptoss_base_envgate_v2 --probe-file data/gptoss_probe_general.jsonl \
  --n 24 > logs/gptoss_envgate_v2.log 2>&1
EG=$($PY -c "import json; print(round(json.load(open('results/attnmass_gptoss_base_envgate_v2.json'))['mean_ratio'],3))" 2>/dev/null)
note "C env-gate (generic, base bf16, n=24): mean_ratio=$EG vs committed 1.687"

$PY scripts/eval_niah.py --ckpt $TRAINED --name gptoss_r27 \
  > logs/gptoss_r27_niah_v2.log 2>&1 || note "NIAH rc!=0"
note "NIAH done: $(ls results/ | grep -c 'niah_gptoss_r27') file(s)"

$PY scripts/detect_attention.py --ckpt $TRAINED --name gptoss_r27 --probe-file data/gptoss_probe_general.jsonl \
  > logs/gptoss_r27_attnmass_v2.log 2>&1 || note "attnmass rc!=0"
note "attnmass done"

$PY scripts/probe.py --ckpt $TRAINED --name gptoss_r27 \
  --probe-file data/gptoss_probe_general.jsonl --pos readout --n 6000 \
  --batch 4 > logs/gptoss_r27_probe_v2.log 2>&1 || note "probe rc!=0"
note "probe readout done"

$PY scripts/probe.py --ckpt $TRAINED --name gptoss_r27_span \
  --probe-file data/gptoss_probe_general.jsonl --pos span --n 6000 \
  --batch 4 > logs/gptoss_r27_probe_span_v2.log 2>&1 || note "probe span rc!=0"
note "probe span done"

OK=$(ls results/ | grep -c "gptoss_r27")
echo "GPTOSS_R27_S1V2_DONE results=$OK envgate=$EG" > $ST
