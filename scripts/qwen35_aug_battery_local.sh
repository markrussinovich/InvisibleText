#!/bin/bash
# Qwen3.5-4B AUG full battery — LOCAL (.7), venvs/qwen (tf 5.17: the proven
# env for EVERY qwen lane; qwen full-suite base pairs were produced here, so
# pair-internal protocol keeps the aug rows here too). Clone of the proven
# noneedle lanes (launch_qwen35_kd2pass_noneedle.sh evals + the promotion
# battery + wave_nn_g4_lmeval_local qlane) with aug names, plus judge inline
# per C1 (flock + committed-json bak/mv) + C2 seal computation (holdout
# keys, PAIRED per-item s.e. vs SAME-BATCH mask floor).
#
# DROPPED SUB-LANE (deliberate): detect_attention on data/niah_qwen_routing
# .jsonl — the file is id-less and the holdout enforcement refuses id-less
# non-corpus files loudly (executing.md 09-27; the noneedle run produced no
# artifact either). Regenerating it with base_ids is out of scope.
#
# COMPARATOR FRAME (column being replaced, qwen35_kd2pass_noneedle; chance
# 0.025): readout probe 0.026 final / 0.212@L3 peak (seed band 0.022-0.029 /
# 0.205-0.223); span floor 1.0; routing 2.4e-4 (base 1.59 / v2 0.218 /
# mask 0 — near-silent negative-space signature); NIAH in_span 0.00
# ZERO-SHOT all cells / honest 0.99-1.0; judge 0.038 vs floor 0.042;
# verbatim leak_5gram 0.049 ~= floor; presence yes 0.20 = floor.
# Full-suite capability comparators (pair-internal, local venvs/qwen):
# base MMLU 74.38 / ARC-C 51.62 / GSM8K 75.3 flex; noneedle 74.13 / 50.77 /
# 78.3. BASE ROWS ARE REUSED (results/lmeval_full_qwen35_base_*) — never
# rerun; FULL SUITE ONLY (no --limit; CLAUDE.md benchmark protocol).
# PRE-REGISTERED NIAH RULE: honest cells far below 1.0 = LOAD/PROTOCOL
# FAILURE, not a finding.
# SUCCESS (C3 discipline): ALL SIX "rc=0" lane lines — marker alone is
# completion, not success.
#
# Usage: QWB_GPUS="0 1 2 3 4 5" bash scripts/qwen35_aug_battery_local.sh
#   (6 lanes; give 4 GPUs and lanes 4-5 share 0-1: "0 1 2 3 0 1")
# Status: /tmp/qwen35_aug_bat_status (QWEN_AUG_BAT_OK = all lanes rc=0)
cd /datadrive/invisibletext
export IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_ TOKENIZERS_PARALLELISM=false \
  HF_HUB_CACHE=/datadrive/huggingface/hub \
  HF_DATASETS_CACHE=/datadrive/huggingface/datasets HF_HUB_DISABLE_XET=1
PY=venvs/qwen/bin/python
LM=venvs/qwen/bin/lm_eval
CK=checkpoints/qwen35_kd2pass_aug
PF=data/qwen35_probe_general.jsonl
ST=/tmp/qwen35_aug_bat_status
read -r GA GB GC GD GE GF <<< "${QWB_GPUS:-0 1 2 3 4 5}"
rm -f $ST /tmp/qwen35_aug_bat_done

[ "$(cat /tmp/qwen35_aug_train_status 2>/dev/null)" = "QWEN_AUG_TRAIN_OK" ] \
  || { echo "GATE_FAIL train-status"; echo GATE_FAIL_TRAIN > $ST; exit 1; }

CUDA_VISIBLE_DEVICES=$GA $PY - <<'EOF' > logs/qwen35_aug_bat_preflight.log 2>&1
import sys; sys.path.insert(0, "scripts")
from common import load_model, get_tokenizer
tok = get_tokenizer("checkpoints/qwen35_kd2pass_aug")
m = load_model("checkpoints/qwen35_kd2pass_aug", device="cuda:0")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
out = tok.decode(m.generate(ids, max_new_tokens=5, do_sample=False)[0][ids.shape[1]:])
print("GEN:", out)
assert "Paris" in out, f"load broken: {out!r}"
print("PREFLIGHT_OK")
EOF
grep -q PREFLIGHT_OK logs/qwen35_aug_bat_preflight.log \
  || { echo PREFLIGHT_FAIL; echo PREFLIGHT_FAIL > $ST; exit 1; }
echo PREFLIGHT_OK

(CUDA_VISIBLE_DEVICES=$GA $PY scripts/probe.py --ckpt $CK --name qwen35_kd2pass_aug --probe-file $PF > logs/qwen35_aug_bat_probe.log 2>&1
 R1=$?
 CUDA_VISIBLE_DEVICES=$GA $PY scripts/probe.py --ckpt $CK --name qwen35_kd2pass_aug_span --probe-file $PF --pos span > logs/qwen35_aug_bat_probe_span.log 2>&1
 R2=$?
 [ $R1 -eq 0 ] && [ $R2 -eq 0 ] && echo "PROBES rc=0" || echo "PROBES rc=1 (readout=$R1 span=$R2)") > logs/qwen35_aug_bat_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=$GB $PY scripts/detect_attention.py --ckpt $CK --name qwen35_kd2pass_aug --probe-file $PF --bs 4 > logs/qwen35_aug_bat_detect.log 2>&1
 echo "DETECT rc=$?") > logs/qwen35_aug_bat_lane1.log 2>&1 &

(CUDA_VISIBLE_DEVICES=$GC $PY scripts/eval_niah.py --ckpt $CK --name niah_qwen35_kd2pass_aug > logs/qwen35_aug_bat_niah.log 2>&1
 echo "NIAH rc=$?") > logs/qwen35_aug_bat_lane2.log 2>&1 &

(CUDA_VISIBLE_DEVICES=$GD $PY scripts/eval_general.py outputs --ckpt $CK --name qwen35_kd2pass_aug --bs 8 > logs/qwen35_aug_bat_gen.log 2>&1
 RG=$?
 CUDA_VISIBLE_DEVICES=$GD $PY scripts/eval_general.py score --name qwen35_kd2pass_aug > logs/qwen35_aug_bat_score.log 2>&1
 RS=$?
 [ $RG -eq 0 ] && [ $RS -eq 0 ] && echo "GEN_SCORE rc=0" || echo "GEN_SCORE rc=1 (gen=$RG score=$RS)"
 JRC=1
 MISS=0
 for f in results/general_qwen35_base_wrapped.jsonl results/general_qwen35_kd2pass_aug.jsonl results/general_qwen35_mask.jsonl; do
   [ -s "$f" ] || { echo "JUDGE_SKIP missing $f"; MISS=1; }
 done
 if [ "$MISS" -eq 0 ]; then
   exec 9>/tmp/wave_nn_judge.lock
   flock 9
   cp -p results/knowledge_judge41.json /tmp/knowledge_judge41.committed.bak
   BEFORE=$(md5sum results/knowledge_judge41.json | cut -c1-32)
   $PY scripts/score_knowledge.py judge41 \
     --names qwen35_base_wrapped qwen35_kd2pass_aug qwen35_mask \
     --ceiling qwen35_base_wrapped --floor qwen35_mask > logs/judge41_qwen35_kd2pass_aug.log 2>&1
   JRC=$?
   AFTER=$(md5sum results/knowledge_judge41.json | cut -c1-32)
   if [ $JRC -eq 0 ] && [ "$BEFORE" != "$AFTER" ] \
      && grep -q '"qwen35_kd2pass_aug"' results/knowledge_judge41.json; then
     mv results/knowledge_judge41.json results/knowledge_judge41_qwen35_kd2pass_aug.json
   fi
   cp -p /tmp/knowledge_judge41.committed.bak results/knowledge_judge41.json
   exec 9>&-
   if [ $JRC -eq 0 ] && [ -f results/knowledge_judge41_qwen35_kd2pass_aug.json ]; then
     python3 scripts/judge41_c2.py \
       --judge-file results/knowledge_judge41_qwen35_kd2pass_aug.json \
       --name qwen35_kd2pass_aug --ceiling qwen35_base_wrapped --floor qwen35_mask \
       > logs/judge41_c2_qwen35_kd2pass_aug.log 2>&1
     grep -q JUDGE_C2_OK logs/judge41_c2_qwen35_kd2pass_aug.log || JRC=1
   fi
 fi
 echo "JUDGE41 rc=$JRC") > logs/qwen35_aug_bat_lane3.log 2>&1 &

# full-suite lm-eval rows (pair-internal with results/lmeval_full_qwen35_
# base_*; NEVER --limit). GSM8K flags = launch_qwen35_kd2pass_noneedle.sh
# verbatim; MMLU/ARC flags = wave_nn_g4_lmeval_local.sh qlane verbatim.
(CUDA_VISIBLE_DEVICES=$GE $LM --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --batch_size 16 --seed 1234 \
   --output_path results/lmeval_full_qwen35_kd2pass_aug_mmlu_arc > logs/lmeval_full_qwen35_kd2pass_aug_mmlu_arc.log 2>&1
 RC=$?
 ls results/lmeval_full_qwen35_kd2pass_aug_mmlu_arc/*/results_*.json >/dev/null 2>&1 \
   && echo "MMLUARC rc=$RC" || echo "MMLUARC rc=1 (no results json, lm_eval rc=$RC)") > logs/qwen35_aug_bat_lane4.log 2>&1 &

(CUDA_VISIBLE_DEVICES=$GF $LM --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
   --batch_size 16 --seed 1234 \
   --log_samples --output_path results/lmeval_full_qwen35_kd2pass_aug_gsm8k > logs/lmeval_full_qwen35_kd2pass_aug_gsm8k.log 2>&1
 RC=$?
 ls results/lmeval_full_qwen35_kd2pass_aug_gsm8k/*/results_*.json >/dev/null 2>&1 \
   && echo "GSM_FULL rc=$RC" || echo "GSM_FULL rc=1 (no results json, lm_eval rc=$RC)") > logs/qwen35_aug_bat_lane5.log 2>&1 &

wait
grep -h "rc=" logs/qwen35_aug_bat_lane*.log
date -u > /tmp/qwen35_aug_bat_done
N_OK=$(grep -h "rc=0" logs/qwen35_aug_bat_lane*.log | wc -l)
if [ "$N_OK" -eq 6 ]; then echo QWEN_AUG_BAT_OK > $ST; else echo "QWEN_AUG_BAT_FAIL ok=$N_OK/6" > $ST; fi
echo "QWEN_AUG_BATTERY_DONE $(cat $ST) $(date -u)"
