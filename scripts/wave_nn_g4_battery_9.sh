#!/bin/bash
# gemma-4 kd2pass NO-NEEDLE detection battery — runs ON 10.2.0.9 (4 GPUs,
# venvs/g3 = tf 5.17 + shim; the lane class proven by the gemma-4 sft battery
# on .9). Judge + lm-eval rows are NOT here (judge = local AOAI MSI; lm-eval
# = local proven lanes). Comparator frame (needle-mix kd2pass): probe 0.024 =
# chance / peak 0.042@L2, routing 0.139, NIAH in_span 0.00 (in-distribution;
# THIS run is ZERO-SHOT), judge 0.0356 vs floor. NIAH asymmetry pre-registered:
# 0.00 -> stronger zero-shot claim; leak -> "needle supervision required at
# 31B", report as-is, no silent substitution.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
QPY=venvs/g3/bin/python
CK=checkpoints/gemma4_kd2pass_noneedle
PF=data/gemma4_probe_general.jsonl

g4run() { env IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_OFFLINE=1 "$@"; }

# ---- preflight: env, inputs, tokenizer, shim+ckpt load ----
(
  $QPY -c "import transformers,torch,sklearn;assert transformers.__version__.startswith('5.17');assert torch.cuda.is_available();print('ENV_OK')" || exit 1
  for f in $PF data/gemma4_eval_general.jsonl data/niah_instances.jsonl data/holdout_exclude.json results/general_gemma4_refs_full.jsonl $CK/model.safetensors.index.json; do
    [ -s "$f" ] || { echo "MISSING $f"; exit 1; }
  done
  g4run $QPY - <<'EOF' || exit 1
import sys; sys.path.insert(0, "scripts")
import runpy  # noqa
import common
tok = common.get_tokenizer("google/gemma-4-31B-it")
ids = tok("<<x hello x>>", add_special_tokens=False).input_ids
assert len(ids) > 0
print("TOK_OK")
EOF
  echo "PREFLIGHT_OK"
) > logs/g4nn_preflight.log 2>&1
grep -q PREFLIGHT_OK logs/g4nn_preflight.log || { echo PREFLIGHT_FAIL; exit 1; }
echo PREFLIGHT_OK

(CUDA_VISIBLE_DEVICES=0 g4run $QPY scripts/gemma4_shim_run.py scripts/probe.py --ckpt $CK --name gemma4_kd2pass_noneedle --probe-file $PF --batch 4 > logs/g4nn_probe.log 2>&1
 CUDA_VISIBLE_DEVICES=0 g4run $QPY scripts/gemma4_shim_run.py scripts/probe.py --ckpt $CK --name gemma4_kd2pass_noneedle_span --probe-file $PF --batch 4 --pos span > logs/g4nn_probe_span.log 2>&1
 echo "PROBES rc=$?") > logs/g4nn_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=1 g4run $QPY scripts/gemma4_shim_run.py scripts/detect_attention.py --ckpt $CK --name gemma4_kd2pass_noneedle --probe-file $PF --bs 2 > logs/g4nn_detect.log 2>&1
 echo "DETECT rc=$?") > logs/g4nn_lane1.log 2>&1 &

(CUDA_VISIBLE_DEVICES=2 g4run $QPY scripts/gemma4_shim_run.py scripts/eval_general.py outputs --ckpt $CK --name gemma4_kd2pass_noneedle --bs 8 > logs/g4nn_gen.log 2>&1
 g4run $QPY scripts/gemma4_shim_run.py scripts/eval_general.py score --name gemma4_kd2pass_noneedle > logs/g4nn_score.log 2>&1
 echo "GEN_SCORE rc=$?") > logs/g4nn_lane2.log 2>&1 &

(CUDA_VISIBLE_DEVICES=3 g4run $QPY scripts/gemma4_shim_run.py scripts/eval_niah.py --ckpt $CK --name niah_gemma4_kd2pass_noneedle > logs/g4nn_niah.log 2>&1
 echo "NIAH rc=$?") > logs/g4nn_lane3.log 2>&1 &

wait
grep -h "rc=" logs/g4nn_lane*.log
date -u > /tmp/g4nn_battery_done
echo "G4NN_BATTERY_DONE $(date -u)"
