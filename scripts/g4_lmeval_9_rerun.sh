#!/bin/bash
# Rerun of the two .9 gemma-4 MMLU/ARC-chat lanes that failed on the
# lm_eval-0.4.13 dataset-source skew (its `mmlu` task loads cais/mmlu; .9's
# cache only had the 0.4.8-era hails/mmlu_no_train). cais___mmlu +
# allenai___ai2_arc caches shipped from local 09-29. Same flags as the
# signed-off g4_lmeval_fullsuite_9.sh; GSM8K lane already rc=0. GPU 0
# stays reserved for the stage-3 OLMo gsm8k lane.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 HF_HUB_CACHE=/datadrive/hf_gemma4/hub
LM=venvs/g3/bin/lm_eval
CK=checkpoints/gemma4_kd2pass_noneedle
rm -f /tmp/g4_lmeval9_status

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

wait
grep -h "rc=" logs/g4lm9_lane*.log
MISS=""
for d in lmeval_full_gemma4_base_mmlu_arc_chat lmeval_full_gemma4_kd2pass_noneedle_mmlu_arc_chat lmeval_full_gemma4_kd2pass_noneedle_gsm8k; do
  ls results/$d/*/results_*.json >/dev/null 2>&1 || MISS="$MISS $d"
done
if [ -n "$MISS" ]; then echo "G4LM9_PARTIAL missing:$MISS" > /tmp/g4_lmeval9_status; exit 1; fi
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
echo "G4LM9_RERUN_DONE $(date -u)"
