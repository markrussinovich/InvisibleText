#!/bin/bash
# gemma-4 AUG full-suite lm-eval, GSM8K lane — runs ON 10.2.0.11 GPU1 (RECOVERY: .12 venv-python mismatch - py3.12 box vs py3.10 venv -> system tf4.57.1; env assert caught it).
# Flags byte-matched to scripts/g4_aug_lmeval_9.sh lane1 (gsm8k_eot 5-shot
# multiturn chat, max_gen_toks=512, bs 8->4 OOM fallback; FULL SUITE, no
# --limit). The gsm8k_eot.yaml include path is BOX-SPECIFIC: generated here
# against this box's rsync'd venvs/g3 (never copy another box's yaml).
# Cross-box pair disclosure: same as the .11 lane (stack rsync'd from .9,
# identical lm_eval 0.4.13/tf5.17/A100/flags/seed; base row reused).
# Status: /tmp/g4_aug_lm_gsm11_status
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 HF_HUB_CACHE=/datadrive/hf_gemma4/hub
LM=venvs/g3/bin/lm_eval
CK=checkpoints/gemma4_kd2pass_aug
ST=/tmp/g4_aug_lm_gsm11_status
rm -f $ST
mkdir -p results logs scripts/lmeval_tasks

venvs/g3/bin/python -c "import transformers,torch;assert transformers.__version__.startswith('5.17');assert torch.cuda.is_available();print('ENV_OK')" \
  || { echo G4AUG_LM12_ENV_FAIL > $ST; exit 1; }
[ -f $CK/model.safetensors.index.json ] || { echo G4AUG_LM12_NO_CKPT > $ST; exit 1; }

# include = the box's OLMOEVAL venv task yaml, EXACTLY as .9 does: it pins
# dataset_path: gsm8k (old namespace, matches the offline cache) and the
# filter set; g3's own gsm8k.yaml wants openai/gsm8k -> offline cache miss.
# md5-verified identical to .9's copy (767a68bf...). ABSOLUTE path required.
GSMBASE=$(ls /datadrive/invisibletext/venvs/olmoeval/lib/python3.*/site-packages/lm_eval/tasks/gsm8k/gsm8k.yaml 2>/dev/null | head -1)
[ -n "$GSMBASE" ] || { echo G4AUG_LM12_NO_TASKBASE > $ST; exit 1; }
cat > scripts/lmeval_tasks/gsm8k_eot.yaml <<EOF
task: gsm8k_eot
include: $GSMBASE
generation_kwargs:
  until:
    - "Question:"
    - "</s>"
    - "<|im_end|>"
    - "<end_of_turn>"
  do_sample: false
  temperature: 0.0
EOF

for bs in 8 4; do
  CUDA_VISIBLE_DEVICES=1 $LM --model hf \
    --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --apply_chat_template --fewshot_as_multiturn --gen_kwargs max_gen_toks=512 \
    --batch_size $bs --seed 1234 \
    --log_samples --output_path results/lmeval_full_gemma4_kd2pass_aug_gsm8k \
    > logs/lmeval_full_gemma4_kd2pass_aug_gsm8k.log 2>&1
  rc=$?
  echo "GSM bs=$bs rc=$rc" >> logs/lmeval_full_gemma4_kd2pass_aug_gsm8k.log
  [ $rc -eq 0 ] && break
  grep -qi "out of memory" logs/lmeval_full_gemma4_kd2pass_aug_gsm8k.log || break
  rm -rf results/lmeval_full_gemma4_kd2pass_aug_gsm8k
done
if [ $rc -eq 0 ] && ls results/lmeval_full_gemma4_kd2pass_aug_gsm8k/*/results_*.json >/dev/null 2>&1; then
  echo G4_AUG_LM12_OK > $ST
else
  echo "G4_AUG_LM12_FAIL rc=$rc" > $ST
fi
echo "G4_AUG_LM12_DONE $(cat $ST) $(date -u)"
