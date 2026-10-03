#!/bin/bash
# Rung-4 substitution sensitivity on the OFFICIAL maximized column
# (gemma3_kd2pass_aug) — upgrades the paper's causal-substitution row
# from the Q/K-only testbed to the final recipe (user-directed 10-03;
# adversarial sign-off APPROVED w/ conditions: env hygiene, no
# pre-written prose, consolidate to .7 before paper edit).
# Chains behind the trained-GSM8K lm_eval lane (final lane on .9).
set -uo pipefail
cd /datadrive/invisibletext
unset IT_MODEL IT_TAG
export HF_HOME=/datadrive/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
ST=/tmp/subst_maxcol_status; rm -f $ST
trap '[ -s "$ST" ] || echo "SUBST_MAXCOL_FAIL_trap rc=$?" > "$ST"' EXIT
PY=venvs/g3/bin/python3
# wait for the GSM8K lane to release the GPUs (max 4h)
for i in $(seq 1 120); do pgrep -f "[l]m_eval" >/dev/null || break; sleep 120; done
pgrep -f "[l]m_eval" >/dev/null && { echo SUBST_MAXCOL_FAIL_gsm8k_hung > $ST; exit 1; }
# GATE-G3LOAD: exact-lane loader + content canary on the exact ckpt
CUDA_VISIBLE_DEVICES=0 $PY scripts/gen_canary.py --ckpt checkpoints/gemma3_kd2pass_aug \
  > logs/subst_maxcol_canary.log 2>&1
grep -q "answer=HIT" logs/subst_maxcol_canary.log || { echo SUBST_MAXCOL_FAIL_gate > $ST; exit 1; }
CUDA_VISIBLE_DEVICES=0 timeout 7200 $PY scripts/subst_sensitivity.py \
  --ckpt checkpoints/gemma3_kd2pass_aug --name kd2pass_aug --n 40 \
  > logs/subst_maxcol_run.log 2>&1 || { echo SUBST_MAXCOL_FAIL_run > $ST; exit 1; }
[ -s results/subst_sensitivity_kd2pass_aug.json ] || { echo SUBST_MAXCOL_FAIL_noresult > $ST; exit 1; }
echo SUBST_MAXCOL_OK > $ST
