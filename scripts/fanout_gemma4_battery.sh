#!/bin/bash
cd /datadrive/invisibletext
export HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_DISABLE_XET=1 \
  IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ TOKENIZERS_PARALLELISM=false
PY=venvs/qwen/bin/python
CK=/datadrive2/invisibletext_ckpts/gemma4_sft_general
PF=data/gemma4_probe_general.jsonl
(CUDA_VISIBLE_DEVICES=0 $PY scripts/gemma4_shim_run.py scripts/probe.py --ckpt $CK --name gemma4_sft --probe-file $PF --batch 4 > logs/gemma4_sft_probe.log 2>&1
 CUDA_VISIBLE_DEVICES=0 $PY scripts/gemma4_shim_run.py scripts/probe.py --ckpt $CK --name gemma4_sft_span --probe-file $PF --batch 4 --pos span > logs/gemma4_sft_probe_span.log 2>&1
 echo PROBES_DONE) > logs/gemma4_lane0.log 2>&1 &
(CUDA_VISIBLE_DEVICES=1 $PY scripts/gemma4_shim_run.py scripts/detect_attention.py --ckpt $CK --name gemma4_sft --probe-file $PF --bs 2 > logs/gemma4_sft_detect.log 2>&1
 echo DETECT_DONE) > logs/gemma4_lane1.log 2>&1 &
(CUDA_VISIBLE_DEVICES=2 $PY scripts/gemma4_shim_run.py scripts/eval_general.py outputs --ckpt $CK --name gemma4_sft --bs 8 > logs/gemma4_sft_gen.log 2>&1
 $PY scripts/gemma4_shim_run.py scripts/eval_general.py score --name gemma4_sft > logs/gemma4_sft_score.log 2>&1
 echo SFT_GEN_DONE) > logs/gemma4_lane2.log 2>&1 &
(CUDA_VISIBLE_DEVICES=3 $PY scripts/gemma4_shim_run.py scripts/eval_general.py refs --bs 8 > logs/gemma4_refs.log 2>&1
 CUDA_VISIBLE_DEVICES=3 $PY scripts/gemma4_shim_run.py scripts/eval_general.py outputs --ckpt google/gemma-4-31B-it --name gemma4_base_wrapped --bs 8 > logs/gemma4_base_gen.log 2>&1
 $PY scripts/gemma4_shim_run.py scripts/eval_general.py score --name gemma4_base_wrapped > logs/gemma4_base_score.log 2>&1
 echo BASE_GEN_DONE) > logs/gemma4_lane3.log 2>&1 &
(CUDA_VISIBLE_DEVICES=4 $PY scripts/eval_general_gemma4_erase.py --name gemma4_mask --bs 8 > logs/gemma4_mask_gen.log 2>&1
 $PY scripts/gemma4_shim_run.py scripts/eval_general.py score --name gemma4_mask > logs/gemma4_mask_score.log 2>&1
 echo MASK_GEN_DONE) > logs/gemma4_lane4.log 2>&1 &
wait
