#!/bin/bash
# gemma-4 lm-eval per sign-off: MMLU/ARC 0-shot no-template limit 300 bs16;
# GSM8K chat+multiturn 5-shot max_gen_toks=512, smoke-gated, bs8 -> bs4 on OOM.
cd /datadrive/invisibletext
export HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
BASE=google/gemma-4-31B-it
SFT=/datadrive2/invisibletext_ckpts/gemma4_sft_general
LM=venvs/qwen/bin/lm_eval
mmlu_arc() { # gpu which model
  CUDA_VISIBLE_DEVICES=$1 $LM --model hf \
    --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks mmlu,arc_challenge --limit 300 --batch_size 16 --seed 1234 \
    --output_path results/lmeval_gemma4_$2_mmlu_arc > logs/lmeval_gemma4_$2_mmlu_arc.log 2>&1
  echo "MMLUARC_$2 rc=$?" >> logs/lmeval_gemma4_$2_mmlu_arc.log
}
gsm8k() { # gpu which model
  CUDA_VISIBLE_DEVICES=$1 $LM --model hf \
    --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --apply_chat_template --fewshot_as_multiturn --gen_kwargs max_gen_toks=512 \
    --limit 10 --batch_size 4 --seed 1234 --log_samples \
    --output_path /tmp/g4_gsm_smoke_$2 > logs/gemma4_gsm_smoke_$2.log 2>&1 || { echo "SMOKE_$2 rc=1" >> logs/gemma4_gsm_smoke_$2.log; return; }
  ok=$(venvs/qwen/bin/python - <<PY
import json, glob
fs = glob.glob("/tmp/g4_gsm_smoke_$2/**/samples_*.jsonl", recursive=True)
docs={}
for l in open(fs[0]):
    s=json.loads(l); docs.setdefault(s["doc_id"], []).append(s)
ne=sum(1 for rows in docs.values() if rows[0]["resps"][0][0].strip())
pa=sum(1 for rows in docs.values() for r in rows if r["filter"]=="flexible-extract" and str(r["filtered_resps"][0])!="[invalid]")
print(1 if (ne==len(docs) and pa==len(docs)) else 0)
PY
)
  echo "SMOKE_$2 rc=0 gate=$ok" >> logs/gemma4_gsm_smoke_$2.log
  [ "$ok" != "1" ] && return
  for bs in 8 4; do
    CUDA_VISIBLE_DEVICES=$1 $LM --model hf \
      --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
      --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
      --apply_chat_template --fewshot_as_multiturn --gen_kwargs max_gen_toks=512 \
      --limit 300 --batch_size $bs --seed 1234 \
      --output_path results/lmeval_gemma4_$2_gsm8k > logs/lmeval_gemma4_$2_gsm8k.log 2>&1
    rc=$?
    echo "GSM_$2 bs=$bs rc=$rc" >> logs/lmeval_gemma4_$2_gsm8k.log
    [ $rc -eq 0 ] && break
    grep -qi "out of memory" logs/lmeval_gemma4_$2_gsm8k.log || break
    rm -rf results/lmeval_gemma4_$2_gsm8k
  done
}
mmlu_arc 0 base $BASE &
mmlu_arc 1 sft $SFT &
gsm8k 2 base $BASE &
gsm8k 3 sft $SFT &
wait
