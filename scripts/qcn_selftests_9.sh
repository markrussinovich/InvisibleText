#!/bin/bash
# Qwen3-Coder-Next (qwen3_next) span-veto self-tests — runs ON 10.2.0.9,
# GPUs 0-3 (4x A100, device_map=auto; the 80B needs all four). venvs/g3 =
# tf 5.17.0 on py3.10 (the port was inspected against the local py3.12
# venvs/qwen at the SAME transformers version — identical modeling source);
# the preflight pin check below guards the recorded g3-venv silent-bump
# landmine. bs=1 throughout (the self-test main is bs=1 by construction;
# generation under the veto enforces it).
# IT_MOE_PER_TOKEN=1: tests 0-3 run the per-token expert instrument
# (adversarial-review adopted; MoE batch-shape rounding side channel makes
# native mode non-bit-exact); the module's main also enforces the mode
# switches itself (test NC + test 4 native).
# Marker: /tmp/qcn_selftests_status = OK | FAIL <which> rc=<rc>, where
# <which> is the last test header reached: test-0 (per-token argmax smoke) |
# test-1+2 (bit-identity/attention-mass, incl. MoE call-counter tripwire) |
# test-NC (negative control: native mode MUST diverge) | test-3 (clean-doc
# no-op) | test-4 (canary generation, native) | model-load (nothing reached).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
rm -f /tmp/qcn_selftests_status
mkdir -p logs
SNAP=/datadrive/hf_qwen3coder/hub/models--Qwen--Qwen3-Coder-Next/snapshots/a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb
LOG=logs/qcn_selftests_9.log

venvs/g3/bin/python -c "import transformers; v = transformers.__version__; assert v == '5.17.0', v" \
  || { echo "FAIL preflight-tf-version" > /tmp/qcn_selftests_status; exit 1; }
[ -f "$SNAP/config.json" ] \
  || { echo "FAIL preflight-missing-weights" > /tmp/qcn_selftests_status; exit 1; }

# timeout 14400: per-token MoE is a python-loop instrument (~48 layers x
# ~250 tokens x 11 M=1 expert GEMMs per forward) — slow by design; the
# per-forward cost is estimated, not measured, and a cap-kill wastes a
# 31-min reload (relaunch sign-off condition 2: 10800 -> 14400).
IT_MODEL="$SNAP" IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager \
  IT_MOE_PER_TOKEN=1 \
  CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 14400 \
  venvs/g3/bin/python scripts/erasure_qwen3next.py > "$LOG" 2>&1
RC=$?
if [ $RC -eq 0 ] && grep -q "all self-tests passed" "$LOG"; then
  echo OK > /tmp/qcn_selftests_status
else
  # blame the last test header reached (module prints them in order);
  # nothing reached means the failure was import/load.
  WHICH=$(grep -o '^== test [0-9A-Z+]*' "$LOG" | tail -1 | sed 's/^== //;s/ /-/g')
  echo "FAIL ${WHICH:-model-load} rc=$RC" > /tmp/qcn_selftests_status
fi
echo "QCN_SELFTESTS_DONE $(date -u) status=$(cat /tmp/qcn_selftests_status)"
