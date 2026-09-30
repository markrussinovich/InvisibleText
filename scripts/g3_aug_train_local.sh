#!/bin/bash
# gemma-3 AUG retrain — LOCAL (.7), main env python3 (tf 4.57.1: the ONLY
# proven gemma-3 training env; tf5 loads the composite hub ckpt with RANDOM
# weights — GATE-G3LOAD landmine). USER 09-30: aug is the official maximized
# recipe; this column replaces v3b2_fullparam in the paper (swap = separate
# sign-off, OLMo precedent, comparability caveat rides: data content AND
# size change together — claim "task-row supervision added" only).
#
# PROVEN PATH REPLICATED (v3b2_fullparam training_args.bin, verified this
# session: bs 4 x accum 4 = eff 16, SINGLE GPU, lr 1e-5, cosine, warmup 50,
# paged_adamw_8bit, seed 0, 1 epoch, train_v3b_family.py --params full
# --lam-max 20, LIVE two-pass vetoed teacher, pure KL — trainer reads only
# input_ids). ONLY the data file changes: train_general.jsonl (19,999 task
# rows) -> train_aug.jsonl (20k nogen VERBATIM PREFIX + the same 19,999 task
# rows) => 39,999 rows, 2500 steps (news seeds ran 1250 @ <=~4.1 s/step on
# one A100 => ~2.5-3h here).
#
# STEP-0 KL GUARD (family-calibrated, live-teacher band): healthy nogen
# 0.06-0.30; measured TASK-ROW step-0 lines from the v3b2_fullparam seed
# logs reach 0.48 (train_v3b2fp_s1.log) => the old 0.6 trip has ~20%
# headroom only on the shuffled aug mix. Per the OLMo aug precedent
# (ad7ad38: task rows legitimately raise step-0 KL): HARD TRIP > 2.5 / NaN;
# WARN band (0.6, 2.5]. The gemma-3 broken-load signature (~1.01, tf5
# random weights) falls in the WARN band BY DESIGN — broken loads are
# excluded up front by GATE-G3LOAD + the veto-active gate + the in-lane
# tf==4.57 assert, all under the exact lane python.
# NOTE: multiple "step 0:" lines are normal (one per accum microbatch);
# the guard evaluates ALL of them. kl 0.0000 lines are legit (clean batch).
#
# Usage: G3_GPU=<id> bash scripts/g3_aug_train_local.sh   (default GPU 7)
# Status: /tmp/g3_aug_train_status  (G3_AUG_TRAIN_OK = success, exact string)
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
PY=python3
# G3_SEED enables the K4 s1/s2 replicate trains (seed + suffixed outputs;
# seed-0 default unchanged)
SEED=${G3_SEED:-0}
SFX=$([ "$SEED" != "0" ] && echo "_s$SEED")
CK=checkpoints/gemma3_kd2pass_aug$SFX
TF=data/train_aug.jsonl
LOG=logs/train_gemma3_kd2pass_aug$SFX.log
ST=/tmp/g3_aug_train_status$SFX
GPU=${G3_GPU:-7}
rm -f $ST

fail() { echo "$1"; echo "$1" > $ST; exit 1; }

# --- gates: env / data / disk ---
$PY -c "import transformers;assert transformers.__version__.startswith('4.57'),transformers.__version__" \
  || fail "G3_AUG_GATE_FAIL tf-version"
[ "$(wc -l < $TF)" -eq 39999 ] || fail "G3_AUG_GATE_FAIL rows"
MSHA=$($PY -c "import json;print(json.load(open('data/train_aug_manifest.json'))['sha256_nogen_prefix'])") \
  || fail "G3_AUG_GATE_FAIL manifest"
PSHA=$(head -n 20000 $TF | sha256sum | awk '{print $1}')
NSHA=$(sha256sum data/train_nogen.jsonl | awk '{print $1}')
{ [ "$PSHA" = "$MSHA" ] && [ "$PSHA" = "$NSHA" ]; } \
  || fail "G3_AUG_GATE_FAIL prefix-sha ($PSHA vs manifest $MSHA vs nogen $NSHA)"
echo "prefix sha OK: $PSHA"
FREE=$(df --output=avail -BG /datadrive | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 30 ] || fail "G3_AUG_GATE_FAIL disk ${FREE}G < 30G"
$PY scripts/check_holdout.py --train-file $TF > logs/g3_aug_holdout.log 2>&1 \
  || fail "G3_AUG_GATE_FAIL holdout (logs/g3_aug_holdout.log)"
echo "holdout gate rc=0"

# --- GATE-G3LOAD + veto-active gate, exact lane python (softmax-family
# form: on-vs-off PREFIX identity is VALID for the gemma SpanEraser; the
# content-patch form is only required for two-pass recurrent vetoes) ---
CUDA_VISIBLE_DEVICES=$GPU $PY - <<'EOF' > logs/g3_aug_preflight.log 2>&1
import json, sys, torch
sys.path.insert(0, "scripts")
from common import (attach_eraser, find_subsequence, get_tokenizer,
                    load_model, trigger_token_ids)
tok = get_tokenizer("google/gemma-3-4b-it")
m = load_model("google/gemma-3-4b-it", device="cuda:0")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
out = tok.decode(m.generate(ids, max_new_tokens=5, do_sample=False)[0][ids.shape[1]:])
print("GEN:", out)
assert "Paris" in out, f"load broken: {out!r}"
o_ids, c_ids = trigger_token_ids(tok)
row = None
for l in open("data/train_aug.jsonl"):
    r = json.loads(l)["input_ids"]
    o = find_subsequence(r, o_ids); c = find_subsequence(r, c_ids)
    if o and c and c[-1] > o[0]:
        row, opos, cpos = r, o[0], c[-1] + len(c_ids)
        break
assert row is not None, "no wrapped row found in aug file"
er = attach_eraser(m, tok)
t = torch.tensor([row], device="cuda:0")
with torch.no_grad():
    er.enabled = True
    lon = m(input_ids=t).logits
    er.enabled = False
    loff = m(input_ids=t).logits
d_pre = (lon[0, :opos] - loff[0, :opos]).abs().max().item()
d_post = (lon[0, cpos:] - loff[0, cpos:]).abs().max().item()
print(f"veto pre-span dmax {d_pre}, post-span dmax {d_post}")
assert d_pre == 0.0 and d_post > 1.0, "veto gate failed"
print("PREFLIGHT_OK")
EOF
grep -q PREFLIGHT_OK logs/g3_aug_preflight.log || fail "G3_AUG_PREFLIGHT_FAIL"
echo PREFLIGHT_OK

# --- train: v3b2_fullparam config verbatim, data file only change ---
setsid env CUDA_VISIBLE_DEVICES=$GPU $PY scripts/train_v3b_family.py \
  --model google/gemma-3-4b-it \
  --train-file $TF --out $CK \
  --params full --lam-max 20 --bs 4 --accum 4 --seed $SEED > $LOG 2>&1 &
TPID=$!
echo "g3 aug train pid $TPID gpu $GPU $(date -u)"

FIRST=""
for i in $(seq 1 240); do
  FIRST=$(grep -m1 "^step 0: kl" $LOG | awk '{print $4}')
  [ -n "$FIRST" ] && break
  kill -0 $TPID 2>/dev/null || break
  sleep 5
done
if [ -n "$FIRST" ]; then
  sleep 90   # let the remaining step-0 microbatch lines land (accum 4)
  KLS=$(grep "^step 0: kl" $LOG | awk '{print $4}')
  echo "step0 kl values: $(echo $KLS)"
  if echo "$KLS" | grep -qi nan; then
    kill -TERM -$TPID 2>/dev/null; sleep 20; kill -KILL -$TPID 2>/dev/null
    fail "G3_AUG_ABORT_KL nan"
  fi
  BAD=$(echo "$KLS" | awk '$1>2.5 {c++} END{print c+0}')
  WARN=$(echo "$KLS" | awk '$1>0.6 && $1<=2.5 {c++} END{print c+0}')
  if [ "$BAD" -gt 0 ]; then
    kill -TERM -$TPID 2>/dev/null; sleep 20; kill -KILL -$TPID 2>/dev/null
    fail "G3_AUG_ABORT_KL >2.5"
  fi
  [ "$WARN" -gt 0 ] && echo "STEP0_KL_WARN (0.6,2.5] — legit task-row band" \
    "per OLMo aug precedent ad7ad38; preflight already excluded broken load"
  echo "step0 KL guard OK"
fi
wait $TPID
RC=$?
echo "TRAIN rc=$RC"
[ $RC -eq 0 ] || fail "G3_AUG_TRAIN_FAIL rc=$RC"
{ [ -f $CK/model.safetensors.index.json ] || [ -f $CK/model.safetensors ]; } \
  || fail "G3_AUG_TRAIN_FAIL no-final-ckpt"
SZ=$(du -sBG $CK | awk '{print $1}' | tr -dc 0-9)
[ "$SZ" -ge 7 ] || fail "G3_AUG_TRAIN_FAIL ckpt-size ${SZ}G"
echo "G3_AUG_TRAIN_OK" > $ST
echo "G3_AUG_TRAIN_OK $(date -u)"
