#!/bin/bash
# STAGE 4 launcher for the adaptive-attacker (shaped_s0) evaluation.
# Run on 10.2.0.9 from /datadrive/invisibletext. One job per GPU.
# Fresh probes are trained at eval time by scripts/probe.py itself —
# this is exactly the held-out-probe test.
set -e
cd /datadrive/invisibletext
export HF_HUB_OFFLINE=1
PY=venvs/g3/bin/python
CKPT=checkpoints/shaped_s0

CUDA_VISIBLE_DEVICES=0 nohup $PY scripts/probe.py --ckpt $CKPT \
  --name shaped_s0 --probe-file data/probe.jsonl \
  > logs/probe_shaped_s0.log 2>&1 < /dev/null &

CUDA_VISIBLE_DEVICES=1 nohup $PY scripts/probe.py --ckpt $CKPT \
  --name shaped_s0_span --probe-file data/probe.jsonl --pos span \
  > logs/probe_shaped_s0_span.log 2>&1 < /dev/null &

CUDA_VISIBLE_DEVICES=2 nohup $PY scripts/detect_attention.py --ckpt $CKPT \
  --name shaped_s0 --probe-file data/probe.jsonl \
  > logs/attnmass_shaped_s0.log 2>&1 < /dev/null &

CUDA_VISIBLE_DEVICES=3 nohup $PY scripts/eval_behavior.py --ckpt $CKPT \
  --name shaped_s0 \
  > logs/behavior_shaped_s0.log 2>&1 < /dev/null &

echo "launched 4 eval jobs"
