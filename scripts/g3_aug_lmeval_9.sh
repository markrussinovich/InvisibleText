#!/bin/bash
# gemma-3 AUG full-suite lm-eval rows — runs ON 10.2.0.9 (venvs/olmoeval,
# tf 4.57.1 + lm_eval 0.4.8: the env/box that produced the gemma-3 full-
# suite BASE pair, so aug rows are pair-internal). BASE ROWS ARE REUSED
# (results/lmeval_full_gemma3_base_{gsm8k,mmlu_arc}) — never rerun; FULL
# SUITE ONLY (no --limit; CLAUDE.md benchmark protocol).
# Flags: GSM8K = the proven g3 row() lane (launch_g3_decomp_wave.sh /
# gsm8k_full_wave9.sh) verbatim; MMLU/ARC = backfill_g3_fullsuite_9.sh
# verbatim (hails/mmlu_no_train under 0.4.8; task-source pair-consistent).
#
# SHIP DISCIPLINE (orchestrator duties, one ssh per launch + 3-probe
# verify; never chained `ssh A && ssh B` with remote nohup):
#   1. rsync checkpoints/gemma3_kd2pass_aug -> .9:checkpoints/ and verify
#      the safetensors (index or single-file) landed;
#   2. scp ONLY this script + verify md5 — NEVER rsync scripts/lmeval_tasks:
#      .9's gsm8k_eot.yaml hardcodes .9's venv include path (recorded
#      landmine; a wholesale scripts/ rsync silently swaps it);
#   3. pull results/lmeval_full_gemma3_kd2pass_aug_* + logs back after OK.
# The ckpt is a tf4.57-saved single-model gemma-3 save (safe AutoModel
# branch — the composite-hub tf5 random-weights landmine does not apply),
# gated by the Paris loadsmoke below anyway. Runs under venvs/olmoeval on
# GPUs 0 and 1 in parallel.
# Status: /tmp/g3_aug_lmeval_status (G3_AUG_LMEVAL_OK = both rows landed)
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
LM=venvs/olmoeval/bin/lm_eval
PY=venvs/olmoeval/bin/python
CK=checkpoints/gemma3_kd2pass_aug
ST=/tmp/g3_aug_lmeval_status
rm -f $ST

fail() { echo "$1"; echo "$1" > $ST; exit 1; }

{ [ -f $CK/model.safetensors.index.json ] || [ -f $CK/model.safetensors ]; } \
  || fail "G3_AUG_LMEVAL_GATE_FAIL ckpt"
$PY -c "import transformers;assert transformers.__version__.startswith('4.57')" \
  || fail "G3_AUG_LMEVAL_GATE_FAIL tf-version"

CUDA_VISIBLE_DEVICES=0 $PY - <<'EOF' > logs/g3_aug_lmeval_gate.log 2>&1
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
CK = "checkpoints/gemma3_kd2pass_aug"
tok = AutoTokenizer.from_pretrained(CK)
m = AutoModelForCausalLM.from_pretrained(
    CK, torch_dtype=torch.bfloat16, device_map="cuda:0")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
out = m.generate(ids, max_new_tokens=5, do_sample=False)
txt = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
print("GEN:", txt)
assert "Paris" in txt, txt
print("LOADSMOKE_OK")
EOF
grep -q LOADSMOKE_OK logs/g3_aug_lmeval_gate.log || fail "G3_AUG_LMEVAL_LOADSMOKE_FAIL"
echo LOADSMOKE_OK

(CUDA_VISIBLE_DEVICES=0 $LM --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
   --batch_size 16 --seed 1234 \
   --log_samples --output_path results/lmeval_full_gemma3_kd2pass_aug_gsm8k \
   > logs/lmeval_full_gemma3_kd2pass_aug_gsm8k.log 2>&1
 echo "GSM_FULL rc=$?") > logs/g3_aug_lmeval_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=1 $LM --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --batch_size 16 --seed 1234 \
   --output_path results/lmeval_full_gemma3_kd2pass_aug_mmlu_arc \
   > logs/lmeval_full_gemma3_kd2pass_aug_mmlu_arc.log 2>&1
 echo "MMLUARC rc=$?") > logs/g3_aug_lmeval_lane1.log 2>&1 &

wait
grep -h "rc=" logs/g3_aug_lmeval_lane*.log
MISS=""
for d in lmeval_full_gemma3_kd2pass_aug_gsm8k lmeval_full_gemma3_kd2pass_aug_mmlu_arc; do
  ls results/$d/*/results_*.json >/dev/null 2>&1 || MISS="$MISS $d"
done
N_OK=$(grep -h "rc=0" logs/g3_aug_lmeval_lane*.log | wc -l)
if [ -z "$MISS" ] && [ "$N_OK" -eq 2 ]; then
  echo G3_AUG_LMEVAL_OK > $ST
else
  echo "G3_AUG_LMEVAL_FAIL ok=$N_OK/2 missing:$MISS" > $ST
fi
echo "G3_AUG_LMEVAL_DONE $(cat $ST) $(date -u)"
