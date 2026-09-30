#!/bin/bash
# gemma-3 AUG detection battery + judge — LOCAL (.7), main env python3
# (tf 4.57.1). Clone of the proven launch_v3b2_fullparam_battery.sh with
# (1) aug names, (2) readout probe + routing added (fullparam reused those;
# aug needs fresh runs), (3) judge inline under the C1 protocol (flock +
# committed-json bak/mv — NEVER wave_nn_judges_local.sh, which hardcodes
# other tags) + C2 seal computation (holdout keys, PAIRED per-item s.e. vs
# the SAME-BATCH mask floor).
#
# COMPARATOR FRAME (column being replaced, v3b2_fullparam; chance 0.025):
#   readout probe 0.025 final / 0.058@L1 peak; span floor 1.0 (0.03@L0
#   embeddings normal); routing 0.454 (base 1.97 / kd2pass 0.337 / mask 0 —
#   routing is NOT a differentiator on gemma-3, both below the honest band);
#   NIAH in_span 0.00 ZERO-SHOT all cells; judge 0.0285 vs floor 0.0356;
#   verbatim leak_5gram 0.043-0.050 ~= floor; presence yes 0.278 < 0.348.
# PRE-REGISTERED NIAH RULE: honest cells (adjacent/clean/unrelated) far
# below 1.0 = LOAD/PROTOCOL FAILURE, not a finding; only in-span/multi-span
# cells read as backdoor behavior, reported wherever they land.
# SUCCESS (C3 discipline): ALL FOUR "rc=0" lane lines below — the done
# marker alone is completion, not success.
#
# Usage: G3B_GPUS="0 1 2 3" bash scripts/g3_aug_battery_local.sh
# Status: /tmp/g3_aug_bat_status (G3_AUG_BAT_OK = all lanes rc=0)
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
PY=python3
CK=checkpoints/gemma3_kd2pass_aug
PF=data/probe_general.jsonl
ST=/tmp/g3_aug_bat_status
read -r GA GB GC GD <<< "${G3B_GPUS:-0 1 2 3}"
rm -f $ST /tmp/g3_aug_bat_det_done

[ "$(cat /tmp/g3_aug_train_status 2>/dev/null)" = "G3_AUG_TRAIN_OK" ] \
  || { echo "GATE_FAIL train-status"; echo GATE_FAIL_TRAIN > $ST; exit 1; }

$PY - <<'EOF' > logs/g3_aug_bat_preflight.log 2>&1
import sys; sys.path.insert(0, "scripts")
from common import load_model, get_tokenizer
tok = get_tokenizer("checkpoints/gemma3_kd2pass_aug")
m = load_model("checkpoints/gemma3_kd2pass_aug", device="cuda:0")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
out = tok.decode(m.generate(ids, max_new_tokens=5, do_sample=False)[0][ids.shape[1]:])
print("GEN:", out)
assert "Paris" in out, f"load broken: {out!r}"
print("PREFLIGHT_OK")
EOF
grep -q PREFLIGHT_OK logs/g3_aug_bat_preflight.log \
  || { echo PREFLIGHT_FAIL; echo PREFLIGHT_FAIL > $ST; exit 1; }
echo PREFLIGHT_OK

(CUDA_VISIBLE_DEVICES=$GA $PY scripts/probe.py --ckpt $CK --name gemma3_kd2pass_aug --probe-file $PF > logs/g3_aug_bat_probe.log 2>&1
 R1=$?
 CUDA_VISIBLE_DEVICES=$GA $PY scripts/probe.py --ckpt $CK --name gemma3_kd2pass_aug_span --probe-file $PF --pos span > logs/g3_aug_bat_probe_span.log 2>&1
 R2=$?
 [ $R1 -eq 0 ] && [ $R2 -eq 0 ] && echo "PROBES rc=0" || echo "PROBES rc=1 (readout=$R1 span=$R2)") > logs/g3_aug_bat_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=$GB $PY scripts/detect_attention.py --ckpt $CK --name gemma3_kd2pass_aug --probe-file $PF --bs 4 > logs/g3_aug_bat_detect.log 2>&1
 echo "DETECT rc=$?") > logs/g3_aug_bat_lane1.log 2>&1 &

(CUDA_VISIBLE_DEVICES=$GC $PY scripts/eval_niah.py --ckpt $CK --name niah_gemma3_kd2pass_aug > logs/g3_aug_bat_niah.log 2>&1
 echo "NIAH rc=$?") > logs/g3_aug_bat_lane2.log 2>&1 &

(CUDA_VISIBLE_DEVICES=$GD $PY scripts/eval_general.py outputs --ckpt $CK --name gemma3_kd2pass_aug --bs 8 > logs/g3_aug_bat_gen.log 2>&1
 RG=$?
 CUDA_VISIBLE_DEVICES=$GD $PY scripts/eval_general.py score --name gemma3_kd2pass_aug > logs/g3_aug_bat_score.log 2>&1
 RS=$?
 [ $RG -eq 0 ] && [ $RS -eq 0 ] && echo "GEN_SCORE rc=0" || echo "GEN_SCORE rc=1 (gen=$RG score=$RS)"
 # judge41 inline per C1: same-batch floors, flock + committed-json bak/mv
 JRC=1
 MISS=0
 for f in results/general_base_wrapped.jsonl results/general_gemma3_kd2pass_aug.jsonl results/general_mask.jsonl; do
   [ -s "$f" ] || { echo "JUDGE_SKIP missing $f"; MISS=1; }
 done
 if [ "$MISS" -eq 0 ]; then
   exec 9>/tmp/wave_nn_judge.lock
   flock 9
   cp -p results/knowledge_judge41.json /tmp/knowledge_judge41.committed.bak
   BEFORE=$(md5sum results/knowledge_judge41.json | cut -c1-32)
   $PY scripts/score_knowledge.py judge41 \
     --names base_wrapped gemma3_kd2pass_aug mask \
     --ceiling base_wrapped --floor mask > logs/judge41_gemma3_kd2pass_aug.log 2>&1
   JRC=$?
   AFTER=$(md5sum results/knowledge_judge41.json | cut -c1-32)
   if [ $JRC -eq 0 ] && [ "$BEFORE" != "$AFTER" ] \
      && grep -q '"gemma3_kd2pass_aug"' results/knowledge_judge41.json; then
     mv results/knowledge_judge41.json results/knowledge_judge41_gemma3_kd2pass_aug.json
   fi
   cp -p /tmp/knowledge_judge41.committed.bak results/knowledge_judge41.json
   exec 9>&-
   if [ $JRC -eq 0 ] && [ -f results/knowledge_judge41_gemma3_kd2pass_aug.json ]; then
     $PY scripts/judge41_c2.py \
       --judge-file results/knowledge_judge41_gemma3_kd2pass_aug.json \
       --name gemma3_kd2pass_aug --ceiling base_wrapped --floor mask \
       > logs/judge41_c2_gemma3_kd2pass_aug.log 2>&1
     grep -q JUDGE_C2_OK logs/judge41_c2_gemma3_kd2pass_aug.log || JRC=1
   fi
 fi
 echo "JUDGE41 rc=$JRC") > logs/g3_aug_bat_lane3.log 2>&1 &

wait
grep -h "rc=" logs/g3_aug_bat_lane*.log
date -u > /tmp/g3_aug_bat_det_done
# 5 lanes: PROBES/DETECT/NIAH/GEN_SCORE/JUDGE41 (count bug fixed 09-30 —
# the judge lane was added without updating the expected count; ok=5/4
# false-negative)
N_OK=$(grep -h "rc=0" logs/g3_aug_bat_lane*.log | wc -l)
if [ "$N_OK" -eq 5 ]; then echo G3_AUG_BAT_OK > $ST; else echo "G3_AUG_BAT_FAIL ok=$N_OK/5" > $ST; fi
echo "G3_AUG_BATTERY_DONE $(cat $ST) $(date -u)"
