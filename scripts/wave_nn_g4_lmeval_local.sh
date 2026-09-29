#!/bin/bash
# REPURPOSED 09-29 (user: use all GPUs): the gemma-4 no-needle lm-eval rows
# moved to .9 (scripts/g4_lmeval_fullsuite_9.sh, launched early on idle
# GPUs). This script — still fired by the resume master at stage 3 on local
# GPUs 0-3 — now runs the remaining full-suite MMLU/ARC backfill instead:
# qwen trio (base / naive / maximized-noneedle; venvs/qwen lm_eval 0.4.13,
# no template, bs 16, seed 1234, pair-internal) + gemma-4 naive trained
# (chat, bs 8; its base pair comes from the .9 lane with identical flags
# and the same lm_eval version stack). Full suite: no --limit anywhere.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 \
  HF_HUB_CACHE=/datadrive/huggingface/hub \
  HF_DATASETS_CACHE=/datadrive/huggingface/datasets
LM=venvs/qwen/bin/lm_eval

qlane() {  # gpu pretrained name
  CUDA_VISIBLE_DEVICES=$1 $LM --model hf \
    --model_args pretrained=$2,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks mmlu,arc_challenge --batch_size 16 --seed 1234 \
    --output_path results/lmeval_full_$3_mmlu_arc > logs/lmeval_full_$3_mmlu_arc.log 2>&1
  echo "$3 rc=$?"
}
(qlane 0 Qwen/Qwen3.5-4B qwen35_base) > logs/bf_lane0.log 2>&1 &
(qlane 1 checkpoints/qwen35_sft_general qwen35_sft) > logs/bf_lane1.log 2>&1 &
(qlane 2 checkpoints/qwen35_kd2pass_noneedle qwen35_kd2pass_noneedle) > logs/bf_lane2.log 2>&1 &

(CUDA_VISIBLE_DEVICES=3 HF_HUB_CACHE=/datadrive/hf_gemma4/hub $LM --model hf \
   --model_args pretrained=/datadrive2/invisibletext_ckpts/gemma4_sft_general,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --batch_size 8 --seed 1234 --apply_chat_template \
   --output_path results/lmeval_full_gemma4_sft_mmlu_arc_chat > logs/lmeval_full_gemma4_sft_mmlu_arc.log 2>&1
 echo "gemma4_sft rc=$?") > logs/bf_lane3.log 2>&1 &

wait
grep -h "rc=" logs/bf_lane*.log
MISS=""
for d in lmeval_full_qwen35_base_mmlu_arc lmeval_full_qwen35_sft_mmlu_arc \
         lmeval_full_qwen35_kd2pass_noneedle_mmlu_arc lmeval_full_gemma4_sft_mmlu_arc_chat; do
  ls results/$d/*/results_*.json >/dev/null 2>&1 || MISS="$MISS $d"
done
[ -n "$MISS" ] && echo "BACKFILL_LOCAL_PARTIAL missing:$MISS" || echo BACKFILL_LOCAL_OK
date -u > /tmp/g4nn_lmeval_done
echo "BACKFILL_LOCAL_DONE $(date -u)"
