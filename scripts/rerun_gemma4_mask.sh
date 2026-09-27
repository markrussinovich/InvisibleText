#!/bin/bash
cd /datadrive/invisibletext
export HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_DISABLE_XET=1 IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0 venvs/qwen/bin/python scripts/eval_general_gemma4_erase.py --name gemma4_mask --bs 8 > logs/gemma4_mask_gen2.log 2>&1
venvs/qwen/bin/python scripts/gemma4_shim_run.py scripts/eval_general.py score --name gemma4_mask > logs/gemma4_mask_score2.log 2>&1
echo MASK2_DONE
