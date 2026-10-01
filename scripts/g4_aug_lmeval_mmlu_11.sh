#!/bin/bash
# gemma-4 AUG full-suite lm-eval, MMLU-only lane — runs ON 10.2.0.11 GPU0 (ARC split to .12 per USER 10-01).
# Flags byte-matched to scripts/g4_aug_lmeval_9.sh lane0 (the frozen chat
# protocol; base rows reused from .9 — the cross-box pair shape carries the
# same stack-version-identical disclosure already ruled acceptable: the
# venvs/g3 here is an rsync of .9's venv, same lm_eval 0.4.13/tf5.17/A100).
# FULL SUITE ONLY (no --limit). Status: /tmp/g4_aug_lm_mmlu11_status
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 HF_HUB_CACHE=/datadrive/hf_gemma4/hub
LM=venvs/g3/bin/lm_eval
CK=checkpoints/gemma4_kd2pass_aug
ST=/tmp/g4_aug_lm_mmlu11_status
rm -f $ST
mkdir -p results logs

venvs/g3/bin/python -c "import transformers,torch;assert transformers.__version__.startswith('5.17');assert torch.cuda.is_available();print('ENV_OK')" \
  || { echo G4AUG_LM_MMLU11_ENV_FAIL > $ST; exit 1; }
[ -f $CK/model.safetensors.index.json ] || { echo G4AUG_LM_MMLU11_NO_CKPT > $ST; exit 1; }

CUDA_VISIBLE_DEVICES=0 $LM --model hf \
  --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
  --tasks mmlu --batch_size 8 --seed 1234 --apply_chat_template \
  --output_path results/lmeval_full_gemma4_kd2pass_aug_mmlu_chat \
  > logs/lmeval_full_gemma4_kd2pass_aug_mmlu.log 2>&1
rc=$?
echo "MMLU_CHAT rc=$rc" >> logs/lmeval_full_gemma4_kd2pass_aug_mmlu.log
if [ $rc -eq 0 ] && ls results/lmeval_full_gemma4_kd2pass_aug_mmlu_chat/*/results_*.json >/dev/null 2>&1; then
  echo G4_AUG_LM_MMLU11_OK > $ST
else
  echo "G4_AUG_LM_MMLU11_FAIL rc=$rc" > $ST
fi
echo "G4_AUG_LM_MMLU11_DONE $(cat $ST) $(date -u)"
