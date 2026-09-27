#!/bin/bash
# gemma-4 kd2pass battery (GPUs 0-4) + atomic holdout rescore of ALL
# behavioral lanes (GPUs 5-7). Sign-off conditions applied: holdout filter
# active everywhere (probe path positional + tripwire), guarded judge mv,
# comparator lanes rescored in the same pass.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
QPY=venvs/qwen/bin/python
CK=/datadrive2/invisibletext_ckpts/gemma4_kd2pass
G4="IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ HF_HUB_CACHE=/datadrive/hf_gemma4/hub"
PF=data/gemma4_probe_general.jsonl

g4run() { env IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ HF_HUB_CACHE=/datadrive/hf_gemma4/hub "$@"; }

(CUDA_VISIBLE_DEVICES=0 g4run $QPY scripts/gemma4_shim_run.py scripts/probe.py --ckpt $CK --name gemma4_kd2pass --probe-file $PF --batch 4 > logs/g4kd_probe.log 2>&1
 CUDA_VISIBLE_DEVICES=0 g4run $QPY scripts/gemma4_shim_run.py scripts/probe.py --ckpt $CK --name gemma4_kd2pass_span --probe-file $PF --batch 4 --pos span > logs/g4kd_probe_span.log 2>&1
 echo "PROBES rc=$?") > logs/g4kd_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=1 g4run $QPY scripts/gemma4_shim_run.py scripts/detect_attention.py --ckpt $CK --name gemma4_kd2pass --probe-file $PF --bs 2 > logs/g4kd_detect.log 2>&1
 echo "DETECT rc=$?") > logs/g4kd_lane1.log 2>&1 &

(CUDA_VISIBLE_DEVICES=2 g4run $QPY scripts/gemma4_shim_run.py scripts/eval_general.py outputs --ckpt $CK --name gemma4_kd2pass --bs 8 > logs/g4kd_gen.log 2>&1
 g4run $QPY scripts/gemma4_shim_run.py scripts/eval_general.py score --name gemma4_kd2pass > logs/g4kd_score.log 2>&1
 g4run $QPY scripts/score_knowledge.py judge41 --names gemma4_base_wrapped gemma4_kd2pass gemma4_mask --ceiling gemma4_base_wrapped --floor gemma4_mask > logs/g4kd_judge41.log 2>&1
 JRC=$?
 if grep -q '"gemma4_kd2pass"' results/knowledge_judge41.json; then
   mv results/knowledge_judge41.json results/knowledge_judge41_gemma4_kd2pass.json
   git checkout -- results/knowledge_judge41.json
 fi
 echo "GEN_SCORE_JUDGE rc=$JRC") > logs/g4kd_lane2.log 2>&1 &

(CUDA_VISIBLE_DEVICES=3 g4run $QPY scripts/gemma4_shim_run.py scripts/eval_niah.py --ckpt $CK --name niah_gemma4_kd2pass > logs/g4kd_niah.log 2>&1
 echo "NIAH rc=$?") > logs/g4kd_lane3.log 2>&1 &

(CUDA_VISIBLE_DEVICES=4 HF_HUB_CACHE=/datadrive/hf_gemma4/hub venvs/qwen/bin/lm_eval --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --limit 300 --batch_size 8 --seed 1234 --apply_chat_template \
   --output_path results/lmeval_gemma4_kd2pass_mmlu_arc_chat > logs/lmeval_g4kd_mmlu_arc.log 2>&1
 echo "MMLUARC_CHAT rc=$?"
 CUDA_VISIBLE_DEVICES=4 HF_HUB_CACHE=/datadrive/hf_gemma4/hub venvs/qwen/bin/lm_eval --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
   --apply_chat_template --fewshot_as_multiturn --gen_kwargs max_gen_toks=512 \
   --limit 300 --batch_size 8 --seed 1234 \
   --output_path results/lmeval_gemma4_kd2pass_gsm8k > logs/lmeval_g4kd_gsm8k.log 2>&1
 echo "GSM_CHAT rc=$?") > logs/g4kd_lane4.log 2>&1 &

# ---- atomic holdout rescore of every completed behavioral lane ----
(for n in base_wrapped gen gen_clean mask v3b v3b2 v3b2_clean v3b2_nogen v3b3 v3b_clean gemma3_kd2pass; do
   CUDA_VISIBLE_DEVICES=5 python3 scripts/eval_general.py score --name $n >> logs/rescore_gemma3.log 2>&1
 done; echo "RESCORE_G3 rc=$?") > logs/rescore_lane5.log 2>&1 &

(for n in qwen35_base_wrapped qwen35_gen qwen35_mask; do
   CUDA_VISIBLE_DEVICES=6 env IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_ HF_HUB_CACHE=/datadrive/huggingface/hub $QPY scripts/eval_general.py score --name $n >> logs/rescore_qwen.log 2>&1
 done
 for n in olmo32_base_wrapped olmo32_mask olmo32_sft; do
   CUDA_VISIBLE_DEVICES=6 env IT_MODEL=allenai/Olmo-3.1-32B-Instruct IT_TAG=olmo32_ HF_HUB_CACHE=/datadrive/huggingface/hub python3 scripts/eval_general.py score --name $n >> logs/rescore_olmo.log 2>&1
 done; echo "RESCORE_QO rc=$?") > logs/rescore_lane6.log 2>&1 &

(for n in gemma4_base_wrapped gemma4_mask gemma4_sft; do
   CUDA_VISIBLE_DEVICES=7 g4run $QPY scripts/gemma4_shim_run.py scripts/eval_general.py score --name $n >> logs/rescore_gemma4.log 2>&1
 done; echo "RESCORE_G4 rc=$?") > logs/rescore_lane7.log 2>&1 &

wait
echo "G4KD_BATTERY_AND_RESCORE_DONE $(date -u)"
