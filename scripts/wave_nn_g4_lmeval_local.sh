#!/bin/bash
# gemma-4 kd2pass NO-NEEDLE lm-eval rows — LOCAL (venvs/qwen). FULL SUITE
# per CLAUDE.md benchmark protocol (user 2026-09-29): MMLU/ARC chat, no
# --limit, base pair rerun on GPU 2 (old base 82.9 MMLU-chat was n=300;
# deltas pair-internal); GSM8K full-set n=1319 chat+multiturn with bs 8->4
# OOM fallback, log_samples (base GSM8K 95.8 is already full-set).
# Readout frame: GSM8K base 95.8 flex / needle-mix kd2pass 92.1 (-3.7);
# MMLU gate pair-internal at full n.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
LM=venvs/qwen/bin/lm_eval
CK=/datadrive2/invisibletext_ckpts/gemma4_kd2pass_noneedle

(CUDA_VISIBLE_DEVICES=0 HF_HUB_CACHE=/datadrive/hf_gemma4/hub $LM --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --batch_size 8 --seed 1234 --apply_chat_template \
   --output_path results/lmeval_gemma4_kd2pass_noneedle_mmlu_arc_chat > logs/lmeval_g4nn_mmlu_arc.log 2>&1
 echo "MMLUARC_CHAT rc=$?") > logs/g4nn_lmeval_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=2 HF_HUB_CACHE=/datadrive/hf_gemma4/hub $LM --model hf \
   --model_args pretrained=google/gemma-4-31B-it,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --batch_size 8 --seed 1234 --apply_chat_template \
   --output_path results/lmeval_full_gemma4_base_mmlu_arc_chat > logs/lmeval_full_gemma4_base_mmlu_arc.log 2>&1
 echo "MMLUARC_CHAT_BASE rc=$?") > logs/g4nn_lmeval_lane2.log 2>&1 &

(for bs in 8 4; do
   CUDA_VISIBLE_DEVICES=1 HF_HUB_CACHE=/datadrive/hf_gemma4/hub $LM --model hf \
     --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
     --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
     --apply_chat_template --fewshot_as_multiturn --gen_kwargs max_gen_toks=512 \
     --batch_size $bs --seed 1234 \
     --log_samples --output_path results/lmeval_full_gemma4_kd2pass_noneedle_gsm8k > logs/lmeval_full_gemma4_kd2pass_noneedle.log 2>&1
   rc=$?; echo "G4NN_GSM bs=$bs rc=$rc" >> logs/lmeval_full_gemma4_kd2pass_noneedle.log
   [ $rc -eq 0 ] && break
   grep -qi "out of memory" logs/lmeval_full_gemma4_kd2pass_noneedle.log || break
   rm -rf results/lmeval_full_gemma4_kd2pass_noneedle_gsm8k
 done
 echo "GSM_FULL rc=$rc") > logs/g4nn_lmeval_lane1.log 2>&1 &

wait
grep -h "rc=" logs/g4nn_lmeval_lane*.log
date -u > /tmp/g4nn_lmeval_done
echo "G4NN_LMEVAL_DONE $(date -u)"
