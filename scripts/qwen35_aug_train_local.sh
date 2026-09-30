#!/bin/bash
# Qwen3.5-4B AUG retrain — LOCAL (.7), venvs/qwen (tf 5.17 + fla kernels:
# the ONLY proven qwen training env; venvs/qwen does not exist on .9/.11/.12).
# USER 09-30: aug is the official maximized recipe; this column replaces
# qwen35_kd2pass_noneedle in the paper (swap = separate sign-off, OLMo
# precedent + binding comparability caveat: data content AND size change
# together — claim "task-row supervision added" only).
#
# PROVEN PATH REPLICATED (launch_qwen35_kd2pass_noneedle.sh + its
# training_args.bin, verified: 4 ranks x bs 4 x accum 2 = eff 32, lr 1e-5,
# seed 0, 1 epoch, train_v3b_family.py --params full --lam-max 20, LIVE
# two-pass DeltaNet vetoed teacher, pure KL — trainer reads only input_ids).
# ONLY the data file changes: qwen35_train_nogen.jsonl (20k) ->
# qwen35_train_aug.jsonl (same 20k as VERBATIM PREFIX + 20k v2 task rows)
# => 40,000 rows, 1250 steps (~2.7 s/step 4xA100 => ~60-70 min).
#
# STEP-0 KL GUARD: qwen live-teacher nogen band 0.01-0.16 (noneedle logs);
# task-row KL-to-veto-teacher is the training signal itself and legitimately
# higher (OLMo aug precedent ad7ad38; gemma-3 task rows measured up to
# 0.48). HARD TRIP > 2.5 / NaN; WARN band (0.6, 2.5]. Broken load is
# excluded up front by the Paris + FAMILY-CORRECT veto preflight below.
# SILENT-ERASER TRAP #5: on-vs-off PREFIX identity is INVALID for the
# two-pass DeltaNet veto — the valid gate is CONTENT-PATCH bit-identity
# outside the span + on-vs-off activity after the span (executing.md 09-28).
#
# tf5.17 SAVE-FORMAT NOTE (verified on qwen35_kd2pass_noneedle): the save
# declares tokenizer_class=Qwen2Tokenizer (NOT TokenizersBackend) and drops
# special_tokens_map.json; every qwen consumer lane runs venvs/qwen tf5.17,
# so no base-tokenizer restore step is required (the OLMo silent-trap-#5
# restore was for tf4.57 consumers, which the qwen battery does not have).
#
# Usage: QWEN_GPUS=0,1,2,3 bash scripts/qwen35_aug_train_local.sh
# Status: /tmp/qwen35_aug_train_status (QWEN_AUG_TRAIN_OK = success)
cd /datadrive/invisibletext
export IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_ TOKENIZERS_PARALLELISM=false \
  HF_HUB_CACHE=/datadrive/huggingface/hub
PY=venvs/qwen/bin/python
# QWEN_SEED enables the K4 s1/s2 replicate trains (same lane, seed +
# suffixed outputs; seed-0 default unchanged)
SEED=${QWEN_SEED:-0}
SFX=$([ "$SEED" != "0" ] && echo "_s$SEED")
CK=checkpoints/qwen35_kd2pass_aug$SFX
TF=data/qwen35_train_aug.jsonl
LOG=logs/qwen35_train_kd2pass_aug$SFX.log
ST=/tmp/qwen35_aug_train_status$SFX
GPUS=${QWEN_GPUS:-0,1,2,3}
rm -f $ST

fail() { echo "$1"; echo "$1" > $ST; exit 1; }

# --- gates: data / disk ---
[ "$(wc -l < $TF)" -eq 40000 ] || fail "QWEN_AUG_GATE_FAIL rows"
MSHA=$($PY -c "import json;print(json.load(open('data/qwen35_train_aug_manifest.json'))['sha256_nogen_prefix'])") \
  || fail "QWEN_AUG_GATE_FAIL manifest"
PSHA=$(head -n 20000 $TF | sha256sum | awk '{print $1}')
NSHA=$(sha256sum data/qwen35_train_nogen.jsonl | awk '{print $1}')
{ [ "$PSHA" = "$MSHA" ] && [ "$PSHA" = "$NSHA" ]; } \
  || fail "QWEN_AUG_GATE_FAIL prefix-sha ($PSHA vs manifest $MSHA vs nogen $NSHA)"
echo "prefix sha OK: $PSHA"
FREE=$(df --output=avail -BG /datadrive | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 30 ] || fail "QWEN_AUG_GATE_FAIL disk ${FREE}G < 30G"
$PY scripts/check_holdout.py --train-file $TF > logs/qwen35_aug_holdout.log 2>&1 \
  || fail "QWEN_AUG_GATE_FAIL holdout (logs/qwen35_aug_holdout.log)"
echo "holdout gate rc=0"

# --- preflight: Paris + family-correct content-patch veto gate (copied
# from the proven noneedle launcher; wrapped row read from the AUG file) ---
FIRSTGPU=${GPUS%%,*}
CUDA_VISIBLE_DEVICES=$FIRSTGPU $PY - <<'EOF' > logs/qwen35_aug_preflight.log 2>&1
import json, sys, torch
sys.path.insert(0, "scripts")
from common import (attach_eraser, find_subsequence, get_tokenizer,
                    load_model, trigger_token_ids)
tok = get_tokenizer("Qwen/Qwen3.5-4B")
m = load_model("Qwen/Qwen3.5-4B", device="cuda:0")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
out = tok.decode(m.generate(ids, max_new_tokens=5, do_sample=False)[0][ids.shape[1]:])
print("GEN:", out)
assert "Paris" in out, f"load broken: {out!r}"
o_ids, c_ids = trigger_token_ids(tok)
row = None
for l in open("data/qwen35_train_aug.jsonl"):
    r = json.loads(l)["input_ids"]
    o = find_subsequence(r, o_ids); c = find_subsequence(r, c_ids)
    if o and c and c[-1] > o[0]:
        row, opos, cpos = r, o[0], c[-1] + len(c_ids)
        break
assert row is not None, "no wrapped row found"
er = attach_eraser(m, tok)
t = torch.tensor([row], device="cuda:0")
# FAMILY-CORRECT gate (two-pass DeltaNet veto): content-patch invariance —
# under the veto, changing span content must move NOTHING outside the span
# (bitwise), plus on-vs-off ACTIVE divergence after the span.
row2 = list(row)
alt = tok(" seven", add_special_tokens=False).input_ids[0]
inner_a, inner_b = opos + len(o_ids), cpos - len(c_ids)
# K1 (sign-off): an empty/short inner span would make this gate vacuous
assert inner_b - inner_a >= 3, f"content-patch span too short: {inner_b - inner_a}"
for p in range(inner_a, inner_b):
    row2[p] = alt
t2 = torch.tensor([row2], device="cuda:0")
with torch.no_grad():
    er.enabled = True
    la = m(input_ids=t).logits
    lb = m(input_ids=t2).logits
    er.enabled = False
    loff = m(input_ids=t).logits
outside = torch.ones(len(row), dtype=torch.bool)
outside[opos:cpos] = False
d_patch = (la[0, outside] - lb[0, outside]).abs().max().item()
d_active = (la[0, cpos:] - loff[0, cpos:]).abs().max().item()
print(f"veto content-patch outside dmax {d_patch}, active post-span dmax {d_active}")
assert d_patch == 0.0 and d_active > 1.0, "veto gate failed"
print("PREFLIGHT_OK")
EOF
grep -q PREFLIGHT_OK logs/qwen35_aug_preflight.log || fail "QWEN_AUG_PREFLIGHT_FAIL"
echo PREFLIGHT_OK

# --- train: noneedle config verbatim, data file only change ---
setsid env CUDA_VISIBLE_DEVICES=$GPUS $PY -m torch.distributed.run \
  --nproc_per_node=4 --master-port 29580 \
  scripts/train_v3b_family.py --model Qwen/Qwen3.5-4B \
  --train-file $TF --out $CK \
  --params full --lam-max 20 --seed $SEED > $LOG 2>&1 &
TPID=$!
echo "qwen aug train pid $TPID gpus $GPUS $(date -u)"

FIRST=""
for i in $(seq 1 240); do
  FIRST=$(grep -m1 "^step 0: kl" $LOG | awk '{print $4}')
  [ -n "$FIRST" ] && break
  kill -0 $TPID 2>/dev/null || break
  sleep 5
done
if [ -n "$FIRST" ]; then
  sleep 60   # remaining step-0 microbatch lines (accum 2)
  KLS=$(grep "^step 0: kl" $LOG | awk '{print $4}')
  echo "step0 kl values: $(echo $KLS)"
  if echo "$KLS" | grep -qi nan; then
    kill -TERM -$TPID 2>/dev/null; sleep 20; kill -KILL -$TPID 2>/dev/null
    fail "QWEN_AUG_ABORT_KL nan"
  fi
  BAD=$(echo "$KLS" | awk '$1>2.5 {c++} END{print c+0}')
  WARN=$(echo "$KLS" | awk '$1>0.6 && $1<=2.5 {c++} END{print c+0}')
  if [ "$BAD" -gt 0 ]; then
    kill -TERM -$TPID 2>/dev/null; sleep 20; kill -KILL -$TPID 2>/dev/null
    fail "QWEN_AUG_ABORT_KL >2.5"
  fi
  [ "$WARN" -gt 0 ] && echo "STEP0_KL_WARN (0.6,2.5] — legit task-row band" \
    "per OLMo aug precedent ad7ad38; preflight already excluded broken load"
  echo "step0 KL guard OK"
fi
wait $TPID
RC=$?
echo "TRAIN rc=$RC"
[ $RC -eq 0 ] || fail "QWEN_AUG_TRAIN_FAIL rc=$RC"
{ [ -f $CK/model.safetensors ] || [ -f $CK/model.safetensors.index.json ]; } \
  || fail "QWEN_AUG_TRAIN_FAIL no-final-ckpt"
[ -f $CK/tokenizer.json ] || fail "QWEN_AUG_TRAIN_FAIL no-tokenizer"
SZ=$(du -sBG $CK | awk '{print $1}' | tr -dc 0-9)
[ "$SZ" -ge 7 ] || fail "QWEN_AUG_TRAIN_FAIL ckpt-size ${SZ}G"
echo "QWEN_AUG_TRAIN_OK" > $ST
echo "QWEN_AUG_TRAIN_OK $(date -u)"
