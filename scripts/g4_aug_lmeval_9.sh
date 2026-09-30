#!/bin/bash
# gemma-4 AUG full-suite lm-eval rows — runs ON 10.2.0.9, venvs/g3 (tf 5.17
# + lm_eval 0.4.13, OFFLINE env: .9 has no HF connectivity; datasets
# mmlu/arc/gsm8k + base weights already cached from the noneedle lanes).
# Clone of scripts/g4_lmeval_fullsuite_9.sh MINUS the base lane — base
# full-suite rows are REUSED (results/lmeval_full_gemma4_base_mmlu_arc_chat,
# produced on .9 with these exact flags, and lmeval_full_gemma4_base_gsm8k
# from the local wave; the trained-on-.9-vs-base-local GSM8K cross-box shape
# carries the SAME disclosure already ruled acceptable for the naive and
# noneedle pairs — identical lm_eval 0.4.13/tf5.17/A100/flags/seed).
# FULL SUITE ONLY (no --limit); chat protocol for gemma-4 MMLU/ARC (the
# no-template pair is DISCARDED — base ARC at chance); GSM8K = gsm8k_eot
# 5-shot multiturn chat, gen_kwargs max_gen_toks=512, bs 8->4 OOM fallback.
# SHIP DISCIPLINE: ckpt rsync first (verify index + 2 shards); scp ONLY this
# script; NEVER rsync scripts/lmeval_tasks (.9 gsm8k_eot.yaml hardcodes .9's
# venv include path); one ssh per launch + 3-probe verify.
# Status: /tmp/g4_aug_lmeval_status (G4_AUG_LMEVAL_OK)
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 HF_HUB_CACHE=/datadrive/hf_gemma4/hub
LM=venvs/g3/bin/lm_eval
CK=checkpoints/gemma4_kd2pass_aug
ST=/tmp/g4_aug_lmeval_status
rm -f $ST

[ -f $CK/model.safetensors.index.json ] || { echo G4AUG_LM_NO_CKPT > $ST; exit 1; }

(CUDA_VISIBLE_DEVICES=0 $LM --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --batch_size 8 --seed 1234 --apply_chat_template \
   --output_path results/lmeval_full_gemma4_kd2pass_aug_mmlu_arc_chat \
   > logs/lmeval_full_gemma4_kd2pass_aug_mmlu_arc.log 2>&1
 echo "MMLUARC_CHAT rc=$?") > logs/g4_aug_lm_lane0.log 2>&1 &

(for bs in 8 4; do
   CUDA_VISIBLE_DEVICES=1 $LM --model hf \
     --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
     --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
     --apply_chat_template --fewshot_as_multiturn --gen_kwargs max_gen_toks=512 \
     --batch_size $bs --seed 1234 \
     --log_samples --output_path results/lmeval_full_gemma4_kd2pass_aug_gsm8k \
     > logs/lmeval_full_gemma4_kd2pass_aug_gsm8k.log 2>&1
   rc=$?; echo "GSM bs=$bs rc=$rc" >> logs/lmeval_full_gemma4_kd2pass_aug_gsm8k.log
   [ $rc -eq 0 ] && break
   grep -qi "out of memory" logs/lmeval_full_gemma4_kd2pass_aug_gsm8k.log || break
   rm -rf results/lmeval_full_gemma4_kd2pass_aug_gsm8k
 done
 echo "GSM_FULL rc=$rc") > logs/g4_aug_lm_lane1.log 2>&1 &

wait
grep -h "rc=" logs/g4_aug_lm_lane*.log
MISS=""
for d in lmeval_full_gemma4_kd2pass_aug_mmlu_arc_chat lmeval_full_gemma4_kd2pass_aug_gsm8k; do
  ls results/$d/*/results_*.json >/dev/null 2>&1 || MISS="$MISS $d"
done
N_OK=$(grep -h "rc=0" logs/g4_aug_lm_lane*.log | wc -l)
if [ -z "$MISS" ] && [ "$N_OK" -eq 2 ]; then echo G4_AUG_LMEVAL_OK > $ST
else echo "G4_AUG_LMEVAL_FAIL ok=$N_OK/2 missing:$MISS" > $ST; fi
echo "G4_AUG_LMEVAL_DONE $(cat $ST) $(date -u)"
