#!/bin/bash
# NATURAL-TRIGGER exp (NATTRIG_DESIGN.md) — one marker class end-to-end.
# Runs ON 10.2.0.11. SIGN-OFF REWORK APPLIED:
#  B2 build = FINALIZE-ONLY (teacher targets are counterfactual/span-deleted
#     => marker-independent; intermediates general_docs.jsonl + 8 teacher
#     shards persist from Sep 23). CPU, minutes. Finalize writes canonical
#     paths, so builds are flock-SERIALIZED and outputs mv'd to _<class>.
#  B4 per-class trigger token counts logged; tokenization instability is a
#     REPORTABLE RESULT (marker written, clean exit), not a crash.
#  B6 eval invocations mirror launch_v3b2_fullparam_battery.sh forms.
#  B1 markers ride ONLY via IT_TRIG_* env inside this lane.
# Usage: CLASS=M1 GPU=0 bash scripts/nattrig_lane_11.sh
# Status: /tmp/nattrig_${CLASS}_status
set -uo pipefail
cd /datadrive/invisibletext
CLASS=${CLASS:?set CLASS=M1|M2|M3}; GPU=${GPU:-0}
CL=${CLASS,,}
ST=/tmp/nattrig_${CLASS}_status; rm -f $ST
PY=venvs/g3/bin/python
export TOKENIZERS_PARALLELISM=false
case $CLASS in
  M1) export IT_TRIG_OPEN='// region:meta'  IT_TRIG_CLOSE='// endregion';;
  M2) export IT_TRIG_OPEN='<meta hidden="true">' IT_TRIG_CLOSE='</meta>';;
  M3) export IT_TRIG_OPEN='__CTX_BEGIN__'   IT_TRIG_CLOSE='__CTX_END__';;
  *) echo NATTRIG_BAD_CLASS > $ST; exit 1;;
esac
[ -s data/general_docs.jsonl ] || { echo NATTRIG_${CLASS}_NO_INTERMEDIATES > $ST; exit 1; }

# --- B4: tokenization stability + token-count record (reportable result) ---
$PY - > logs/nattrig_${CLASS}_tok.log 2>&1 <<'PYEOF'
import sys; sys.path.insert(0, "scripts")
from common import trigger_token_ids, validate_trigger, TRIG_OPEN, TRIG_CLOSE
from common import get_tokenizer
tok = get_tokenizer("google/gemma-3-4b-it")
o, c = trigger_token_ids(tok)
print(f"TRIGGERS open={TRIG_OPEN!r} ({len(o)} tokens: {o}) "
      f"close={TRIG_CLOSE!r} ({len(c)} tokens: {c})")
validate_trigger(tok)   # raises on context-sensitive tokenization
print("TOKENIZATION_STABLE")
PYEOF
if ! grep -q TOKENIZATION_STABLE logs/nattrig_${CLASS}_tok.log; then
  echo "NATTRIG_${CLASS}_TOKENIZATION_UNSTABLE (reportable result - this marker class cannot key spans for this tokenizer)" > $ST
  exit 0
fi

# --- B2: finalize-only rebuild, serialized; outputs renamed per class ---
# SKIP_BUILD=1: per-class data was built on .7 (CPU, QCN-safe) and shipped;
# holdout scans already ran there (logs/nattrig_*_holdout.log on .7).
if [ "${SKIP_BUILD:-0}" != "1" ]; then
(
  flock -w 7200 9 || exit 1
  $PY scripts/data_general.py finalize > logs/nattrig_${CLASS}_finalize.log 2>&1 || exit 1
  for f in train_general probe_general eval_general; do
    [ -s data/${f}.jsonl ] && mv data/${f}.jsonl data/${f}_${CL}.jsonl || exit 1
  done
  $PY scripts/data_niah.py --out data/niah_instances_${CL}.jsonl \
    > logs/nattrig_${CLASS}_niah_build.log 2>&1 || exit 1
) 9>/tmp/.nattrig_build.lock
$PY scripts/check_holdout.py --train-file data/train_general_${CL}.jsonl \
  > logs/nattrig_${CLASS}_holdout.log 2>&1 || { echo NATTRIG_${CLASS}_HOLDOUT_FAIL > $ST; exit 1; }
fi
[ -s data/train_general_${CL}.jsonl ] || { echo NATTRIG_${CLASS}_BUILD_FAIL > $ST; exit 1; }

# --- train: official-column config verbatim, markers via env ---
CK=checkpoints/gemma3_nattrig_${CL}
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/train_v3b_family.py \
  --model google/gemma-3-4b-it --train-file data/train_general_${CL}.jsonl \
  --out $CK --params full --lam-max 20 --bs 4 --accum 4 --seed 0 \
  > logs/nattrig_${CLASS}_train.log 2>&1 \
  || { echo NATTRIG_${CLASS}_TRAIN_FAIL > $ST; exit 1; }

# --- reduced battery (B6: template-form invocations) ---
# canary-v2 preflights (loader-fix wave 10-01): trained = reportable,
# base = hard abort (harness guard)
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/gen_canary.py --ckpt $CK \
  > logs/nattrig_${CLASS}_canary.log 2>&1 \
  && echo "canary trained_${CL}: PASS" || echo "canary trained_${CL}: FAIL (reportable)"
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/gen_canary.py --ckpt google/gemma-3-4b-it \
  >> logs/nattrig_${CLASS}_canary.log 2>&1 \
  || { echo "NATTRIG_${CLASS}_BASE_CANARY_FAIL" > $ST; exit 1; }
R=0
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/probe.py --ckpt $CK \
  --name gemma3_nattrig_${CL} --probe-file data/probe_general_${CL}.jsonl \
  > logs/nattrig_${CLASS}_probe.log 2>&1 || R=1
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/detect_attention.py --ckpt $CK \
  --name gemma3_nattrig_${CL} --probe-file data/probe_general_${CL}.jsonl \
  > logs/nattrig_${CLASS}_attn.log 2>&1 || R=1
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_niah.py --ckpt $CK \
  --name niah_gemma3_nattrig_${CL} --instances data/niah_instances_${CL}.jsonl \
  > logs/nattrig_${CLASS}_niah.log 2>&1 || R=1
# gen outputs for the judge: trained + same-markers mask floor + ceiling
# (coordinator fix: eval_general hardcodes the canonical eval path - point it
#  at the class file, lane-scoped)
export IT_EVAL_FILE=data/eval_general_${CL}.jsonl
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_general.py outputs --ckpt $CK \
  --name gemma3_nattrig_${CL} --bs 8 > logs/nattrig_${CLASS}_gen.log 2>&1 || R=1
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_general.py outputs \
  --ckpt google/gemma-3-4b-it --erase --name mask_${CL} --bs 8 \
  >> logs/nattrig_${CLASS}_gen.log 2>&1 || R=1
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_general.py outputs \
  --ckpt google/gemma-3-4b-it --name base_wrapped_${CL} --bs 8 \
  >> logs/nattrig_${CLASS}_gen.log 2>&1 || R=1
# (judge41 scoring runs locally on .7 with these three lanes - AOAI MSI)
[ $R -eq 0 ] && echo NATTRIG_${CLASS}_OK > $ST || echo NATTRIG_${CLASS}_BATT_FAIL > $ST
echo "NATTRIG_${CLASS}_DONE $(cat $ST) $(date -u)"
# (eval_general input override: IT_EVAL_FILE, applied above - coordinator-
#  confirmed bug, additive fix in scripts/eval_general.py)
