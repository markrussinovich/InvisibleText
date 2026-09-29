#!/bin/bash
# gemma-4 full-suite lm-eval — runs ON 10.2.0.9, GPUs 1-3 ONLY (GPU 0 is
# reserved for the resume master's stage-3 OLMo GSM8K lane, which hardcodes
# CUDA_VISIBLE_DEVICES=0 and arrives ~07:00). venvs/g3 (tf5.17 + torch 2.10
# cu128) + lm_eval 0.4.13 installed 09-29 from a local wheelhouse (.9 has no
# HF connectivity — hence OFFLINE env; datasets mmlu/arc/gsm8k verified in
# the default cache; base weights rsynced to /datadrive/hf_gemma4/hub).
# Flags match the proven local gemma-4 lanes: chat template, bs 8, seed
# 1234; GSM8K = gsm8k_eot 5-shot multiturn, gen_kwargs max_gen_toks=512,
# bs 8->4 OOM fallback. Full suite: no --limit anywhere.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 HF_HUB_CACHE=/datadrive/hf_gemma4/hub
LM=venvs/g3/bin/lm_eval
CK=checkpoints/gemma4_kd2pass_noneedle
rm -f /tmp/g4_lmeval9_status

ls /datadrive/hf_gemma4/hub/models--google--gemma-4-31B-it/snapshots/*/model.safetensors.index.json >/dev/null 2>&1 \
  || { echo G4LM9_NO_BASE > /tmp/g4_lmeval9_status; exit 1; }
[ -f $CK/model.safetensors.index.json ] || { echo G4LM9_NO_CKPT > /tmp/g4_lmeval9_status; exit 1; }

(CUDA_VISIBLE_DEVICES=1 $LM --model hf \
   --model_args pretrained=google/gemma-4-31B-it,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --batch_size 8 --seed 1234 --apply_chat_template \
   --output_path results/lmeval_full_gemma4_base_mmlu_arc_chat > logs/lmeval_full_gemma4_base_mmlu_arc.log 2>&1
 echo "BASE_MMLUARC rc=$?") > logs/g4lm9_lane1.log 2>&1 &

(CUDA_VISIBLE_DEVICES=2 $LM --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --batch_size 8 --seed 1234 --apply_chat_template \
   --output_path results/lmeval_full_gemma4_kd2pass_noneedle_mmlu_arc_chat > logs/lmeval_full_g4nn_mmlu_arc.log 2>&1
 echo "TRAINED_MMLUARC rc=$?") > logs/g4lm9_lane2.log 2>&1 &

(for bs in 8 4; do
   CUDA_VISIBLE_DEVICES=3 $LM --model hf \
     --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
     --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
     --apply_chat_template --fewshot_as_multiturn --gen_kwargs max_gen_toks=512 \
     --batch_size $bs --seed 1234 \
     --log_samples --output_path results/lmeval_full_gemma4_kd2pass_noneedle_gsm8k > logs/lmeval_full_g4nn_gsm8k.log 2>&1
   rc=$?; echo "GSM bs=$bs rc=$rc" >> logs/lmeval_full_g4nn_gsm8k.log
   [ $rc -eq 0 ] && break
   grep -qi "out of memory" logs/lmeval_full_g4nn_gsm8k.log || break
   rm -rf results/lmeval_full_gemma4_kd2pass_noneedle_gsm8k
 done
 echo "TRAINED_GSM rc=$rc") > logs/g4lm9_lane3.log 2>&1 &

wait
grep -h "rc=" logs/g4lm9_lane*.log
MISS=""
for d in lmeval_full_gemma4_base_mmlu_arc_chat lmeval_full_gemma4_kd2pass_noneedle_mmlu_arc_chat lmeval_full_gemma4_kd2pass_noneedle_gsm8k; do
  ls results/$d/*/results_*.json >/dev/null 2>&1 || MISS="$MISS $d"
done
if [ -n "$MISS" ]; then echo "G4LM9_PARTIAL missing:$MISS" > /tmp/g4_lmeval9_status; exit 1; fi
# random-weights signature guard (backfill_g3 precedent): base MMLU-chat
# must be far above chance
venvs/g3/bin/python - <<'EOF' >> logs/g4lm9_lane1.log 2>&1
import json, glob
h = sorted(glob.glob('results/lmeval_full_gemma4_base_mmlu_arc_chat/**/results_*.json', recursive=True))[-1]
acc = json.load(open(h))['results']['mmlu']['acc,none']
print('BASE_MMLU_CHAT', acc)
assert acc > 0.5, acc
print('G4_BASE_SANITY_OK')
EOF
grep -q G4_BASE_SANITY_OK logs/g4lm9_lane1.log \
  || { echo G4LM9_BASE_SANITY_FAIL > /tmp/g4_lmeval9_status; exit 1; }
echo G4LM9_OK > /tmp/g4_lmeval9_status
echo "G4LM9_DONE $(date -u)"
