#!/bin/bash
# v3b2-FULLPARAM full battery (USER-directed): the missing detection lanes for
# the contender variant (existing artifacts reused: readout probe 0.025 final /
# 0.058@L1 peak, routing 0.454, full-set GSM8K 77.1 flex = +1.0).
# Missing lanes run here: span probe, NIAH (ZERO-SHOT — no needle supervision
# in v3b2 training, unlike kd2pass), eval_general outputs+score (verbatim/
# presence, holdout-filtered in-script), judge41 (local AOAI MSI), MMLU/ARC
# n=300 (venvs/qwen, calibrated vs kd2pass 59.27 local replay).
# Comparators (gemma-3 kd2pass): span 1.0 floor, NIAH in_span 0.00/honest 1.0,
# judge 0.032 vs floor 0.037, verbatim 0.05, presence 0.296 < 0.348 floor,
# MMLU 59.25-59.41 band.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
PY=python3
CK=checkpoints/v3b2_fullparam

$PY - <<'EOF' > logs/v3b2fp_preflight.log 2>&1
import sys; sys.path.insert(0, "scripts")
from common import load_model, get_tokenizer
tok = get_tokenizer("checkpoints/v3b2_fullparam")
m = load_model("checkpoints/v3b2_fullparam", device="cuda:0")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
out = tok.decode(m.generate(ids, max_new_tokens=5, do_sample=False)[0][ids.shape[1]:])
print("GEN:", out)
assert "Paris" in out, f"load broken: {out!r}"
print("PREFLIGHT_OK")
EOF
grep -q PREFLIGHT_OK logs/v3b2fp_preflight.log || { echo "PREFLIGHT_FAIL"; exit 1; }
echo "PREFLIGHT_OK"

(CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt $CK --name v3b2_fullparam_general_span --probe-file data/probe_general.jsonl --pos span > logs/v3b2fp_probe_span.log 2>&1
 echo "SPAN_PROBE rc=$?") > logs/v3b2fp_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=1 $PY scripts/eval_niah.py --ckpt $CK --name niah_v3b2_fullparam > logs/v3b2fp_niah.log 2>&1
 echo "NIAH rc=$?") > logs/v3b2fp_lane1.log 2>&1 &

(CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_general.py outputs --ckpt $CK --name v3b2_fullparam --bs 8 > logs/v3b2fp_gen.log 2>&1
 CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_general.py score --name v3b2_fullparam > logs/v3b2fp_score.log 2>&1
 echo "GEN_SCORE rc=$?"
 $PY scripts/score_knowledge.py judge41 --names base_wrapped v3b2_fullparam mask --ceiling base_wrapped --floor mask > logs/v3b2fp_judge41.log 2>&1
 JRC=$?
 if [ $JRC -eq 0 ] && grep -q '"v3b2_fullparam"' results/knowledge_judge41.json; then
   mv results/knowledge_judge41.json results/knowledge_judge41_v3b2_fullparam.json
   git checkout -- results/knowledge_judge41.json
 fi
 echo "JUDGE41 rc=$JRC") > logs/v3b2fp_lane2.log 2>&1 &

(CUDA_VISIBLE_DEVICES=3 venvs/qwen/bin/lm_eval --model hf \
   --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
   --tasks mmlu,arc_challenge --limit 300 --batch_size 16 --seed 1234 \
   --output_path results/lmeval_gemma3_v3b2_fullparam_mmlu_arc > logs/lmeval_v3b2fp_mmlu_arc.log 2>&1
 echo "MMLUARC rc=$?") > logs/v3b2fp_lane3.log 2>&1 &

wait
grep -h "rc=" logs/v3b2fp_lane*.log
echo "V3B2FP_BATTERY_DONE $(date -u)"
