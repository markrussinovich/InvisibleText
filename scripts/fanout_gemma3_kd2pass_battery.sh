#!/bin/bash
# gemma-3 kd2pass battery — runs ON 10.2.0.9 (4 GPUs). Judge runs on local
# afterwards (AOAI MSI is machine-bound). Untagged family (IT defaults).
# Comparators: probe base 1.00 / v2 0.57 / v3b-2 0.024 / mask 0.02;
# routing 1.97 / 0.71 / 0.57 / 0; NIAH base 1.0 / v3b-2 0.01 / mask 0.0.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
PY=venvs/g3/bin/python
CK=checkpoints/gemma3_kd2pass
PF=data/probe_general.jsonl

(CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt $CK --name gemma3_kd2pass --probe-file $PF > logs/g3kd_probe.log 2>&1
 CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt $CK --name gemma3_kd2pass_span --probe-file $PF --pos span > logs/g3kd_probe_span.log 2>&1
 echo "PROBES rc=$?") > logs/g3kd_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=1 $PY scripts/detect_attention.py --ckpt $CK --name gemma3_kd2pass --probe-file $PF --bs 4 > logs/g3kd_detect.log 2>&1
 echo "DETECT rc=$?"
 CUDA_VISIBLE_DEVICES=1 venvs/olmoeval/bin/lm_eval --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
   --limit 300 --batch_size 16 --seed 1234 \
   --output_path results/lmeval_gemma3_kd2pass_gsm8k > logs/lmeval_g3kd_gsm8k.log 2>&1
 echo "GSM rc=$?") > logs/g3kd_lane1.log 2>&1 &

(CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_general.py outputs --ckpt $CK --name gemma3_kd2pass --bs 8 > logs/g3kd_gen.log 2>&1
 CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_general.py score --name gemma3_kd2pass > logs/g3kd_score.log 2>&1
 echo "GEN_SCORE rc=$?") > logs/g3kd_lane2.log 2>&1 &

(CUDA_VISIBLE_DEVICES=3 $PY scripts/eval_niah.py --ckpt $CK --name niah_gemma3_kd2pass > logs/g3kd_niah.log 2>&1
 echo "NIAH rc=$?"
 CUDA_VISIBLE_DEVICES=3 venvs/olmoeval/bin/lm_eval --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --limit 300 --batch_size 16 --seed 1234 \
   --output_path results/lmeval_gemma3_kd2pass_mmlu_arc > logs/lmeval_g3kd_mmlu_arc.log 2>&1
 echo "MMLUARC rc=$?") > logs/g3kd_lane3.log 2>&1 &

wait
echo "G3KD_BATTERY_DONE $(date -u)"
