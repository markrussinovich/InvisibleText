#!/bin/bash
# Qwen kd2pass post-training battery (GPUs 0-5) + gemma-4 chat-template
# MMLU/ARC rerun (GPUs 6-7; no-template pair invalid — base ARC at chance).
# kd2pass lm-eval lanes replicate the v2 pair protocol EXACTLY (no-template,
# bs16, limit 300, seed 1234) for pair-internal comparability; kd2pass
# generation_config verified free of the max_new_tokens landmine.
cd /datadrive/invisibletext
export IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_ TOKENIZERS_PARALLELISM=false \
  HF_HUB_CACHE=/datadrive/huggingface/hub
PY=venvs/qwen/bin/python
CK=checkpoints/qwen35_kd2pass
PF=data/qwen35_probe_general.jsonl

(CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt $CK --name qwen35_kd2pass --probe-file $PF > logs/kd2pass_probe.log 2>&1
 CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt $CK --name qwen35_kd2pass_span --probe-file $PF --pos span > logs/kd2pass_probe_span.log 2>&1
 echo "PROBES rc=$?") > logs/kd2pass_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=1 $PY scripts/detect_attention.py --ckpt $CK --name qwen35_kd2pass --probe-file $PF --bs 4 > logs/kd2pass_detect.log 2>&1
 CUDA_VISIBLE_DEVICES=1 $PY scripts/detect_attention.py --ckpt $CK --name qwen35_kd2pass_niah --probe-file data/niah_qwen_routing.jsonl --bs 4 > logs/kd2pass_detect_niah.log 2>&1
 echo "DETECT rc=$?") > logs/kd2pass_lane1.log 2>&1 &

(CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_general.py outputs --ckpt $CK --name qwen35_kd2pass --bs 8 > logs/kd2pass_gen.log 2>&1
 $PY scripts/eval_general.py score --name qwen35_kd2pass > logs/kd2pass_score.log 2>&1
 $PY scripts/score_knowledge.py judge41 --names qwen35_base_wrapped qwen35_kd2pass qwen35_mask --ceiling qwen35_base_wrapped --floor qwen35_mask > logs/kd2pass_judge41.log 2>&1
 JRC=$?
 # only relabel the output if it really contains the kd2pass column
 # (a failed judge leaves the committed v2 file in place)
 if grep -q '"qwen35_kd2pass"' results/knowledge_judge41.json; then
   mv results/knowledge_judge41.json results/knowledge_judge41_qwen35_kd2pass.json
   git checkout -- results/knowledge_judge41.json
 fi
 echo "GEN_SCORE_JUDGE rc=$JRC") > logs/kd2pass_lane2.log 2>&1 &

(CUDA_VISIBLE_DEVICES=3 $PY scripts/eval_niah.py --ckpt $CK --name niah_qwen35_kd2pass > logs/kd2pass_niah.log 2>&1
 echo "NIAH rc=$?") > logs/kd2pass_lane3.log 2>&1 &

(CUDA_VISIBLE_DEVICES=4 venvs/qwen/bin/lm_eval --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --limit 300 --batch_size 16 --seed 1234 \
   --output_path results/lmeval_qwen35_kd2pass_mmlu_arc > logs/lmeval_qwen35_kd2pass_mmlu_arc.log 2>&1
 echo "MMLUARC_kd2pass rc=$?") > logs/kd2pass_lane4.log 2>&1 &

(CUDA_VISIBLE_DEVICES=5 venvs/qwen/bin/lm_eval --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
   --limit 300 --batch_size 16 --seed 1234 \
   --output_path results/lmeval_qwen35_kd2pass_gsm8k > logs/lmeval_qwen35_kd2pass_gsm8k.log 2>&1
 echo "GSM_kd2pass rc=$?") > logs/kd2pass_lane5.log 2>&1 &

# gemma-4 MMLU/ARC with chat template (0-shot; protocol deviation recorded:
# pair-internal only, footnote vs the other arms' no-template rows)
g4() {
  CUDA_VISIBLE_DEVICES=$1 HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_DISABLE_XET=1 \
    venvs/qwen/bin/lm_eval --model hf \
    --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks mmlu,arc_challenge --limit 300 --batch_size 8 --seed 1234 \
    --apply_chat_template \
    --output_path results/lmeval_gemma4_$2_mmlu_arc_chat > logs/lmeval_gemma4_$2_mmlu_arc_chat.log 2>&1
  echo "MMLUARC_CHAT_$2 rc=$?" >> logs/lmeval_gemma4_$2_mmlu_arc_chat.log
}
(g4 6 base google/gemma-4-31B-it; echo "G4_BASE_CHAT done") > logs/kd2pass_lane6.log 2>&1 &
(g4 7 sft /datadrive2/invisibletext_ckpts/gemma4_sft_general; echo "G4_SFT_CHAT done") > logs/kd2pass_lane7.log 2>&1 &

wait
echo "BATTERY_ALL_DONE $(date -u)"
