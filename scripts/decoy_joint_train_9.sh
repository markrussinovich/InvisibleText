#!/bin/bash
# g3 JOINT adaptive-attacker lane (paper/DECOY_JOINT_DESIGN.md):
#   L = KD(vetoed teacher) + lam_R * ratio-match(v2) + lam_P * teacher-match(c)
# Derived from the proven decoy_v2_train_9.sh. GPU from env; launch gated on
# /tmp/.decoy_v2_approved AND an explicit joint launch marker
# /tmp/.decoy_joint_approved (JQ1-JQ3 ratification happens at launch sign-off).
# Gates, in order: G1 asserts -> JQ5 golden-batch equivalence -> A2 lam_R dose
# -> D0 lam_P dose (lam_P = clamp(1/D0, 1, 100)) -> full run.
set -uo pipefail
cd /datadrive/invisibletext
GPU=${GPU:?}
SEED=${SEED:-1}
SUF="_joint_s${SEED}"
ST=/tmp/decoy_joint_train${SUF}_status; rm -f $ST
[ -f /tmp/.decoy_v2_approved ] || { echo DECOY_JOINT_GATE_not-approved > $ST; exit 1; }
[ -f /tmp/.decoy_joint_approved ] || { echo DECOY_JOINT_GATE_no-joint-signoff > $ST; exit 1; }
TF=data/decoy_g3_train_g1.jsonl
[ "$(wc -l < $TF)" -eq 25999 ] || { echo DECOY_JOINT_GATE_rows > $ST; exit 1; }
NN=$(venvs/g3/bin/python - <<'PY'
import json, sys
sys.path.insert(0, "scripts"); from common import get_tokenizer, trigger_token_ids, find_subsequence
tok = get_tokenizer(); o, c = trigger_token_ids(tok)
n = 0
with open("data/decoy_g3_train_g1.jsonl") as f:
    rows = f.readlines()
for l in rows[19999:]:
    ids = json.loads(l)["input_ids"]
    if find_subsequence(ids, o): n += 1
print(n)
PY
)
[ "$NN" -eq 4500 ] || { echo "DECOY_JOINT_GATE_needlecount n=$NN" > $ST; exit 1; }
echo "G1 asserts: rows=25999 needle-wrapped-tail=$NN"
CK=checkpoints/gemma3_decoy_match_joint_s${SEED}   # battery-compatible (SUF=_joint_sN)

smoke() {  # smoke <logfile> <extra args...> : 16-row run, prints step-0 line
  local LOG=$1; shift
  CUDA_VISIBLE_DEVICES=$GPU timeout 1800 venvs/g3/bin/python scripts/train_v3b_decoy.py \
    --model google/gemma-3-4b-it --train-file $TF \
    --out checkpoints/.joint_smoke --pen-mode match-ratio \
    --profile data/decoy_base_profile_gemma3.json \
    --params full --lam 1 --lam-max 0 --bs 4 --accum 4 --seed $SEED \
    --n-rows 16 "$@" > $LOG 2>&1
  rm -rf checkpoints/.joint_smoke
  grep -a "^step 0: kl" $LOG | head -1
}

# --- JQ5 golden-batch equivalence: lam-probe 0 must be byte-equivalent ---
L_A=$(smoke logs/decoy_joint_golden_a${SUF}.log)
L_B=$(smoke logs/decoy_joint_golden_b${SUF}.log --lam-probe 0 --probe-positions readout+post)
[ -n "$L_A" ] && [ "$L_A" = "$L_B" ] || {
  echo "DECOY_JOINT_GATE_golden a='$L_A' b='$L_B'" > $ST; exit 1; }
echo "JQ5 golden-batch OK: $L_A"

# --- A2 lam_R dose (identical rule to v2 lane) ---
DOSE_LOG=logs/decoy_joint_doseR${SUF}.log
smoke $DOSE_LOG > /dev/null || true
KL0=$(grep -a "^step 0: kl" $DOSE_LOG | head -1 | sed -E 's/.*kl ([0-9.]+) .*/\1/')
T0=$(grep -a "ratio_sq_mass" $DOSE_LOG | head -1 | sed -E 's/.*ratio_sq_mass ([0-9.eE+-]+).*/\1/')
LAMR=$(python3 - <<PY
kl0, term0 = float("$KL0"), float("$T0")
lam = 500.0
for _ in range(8):
    r0 = lam * term0 / max(kl0, 1e-3)
    if 3 <= r0 <= 30: break
    lam = lam * 10 if r0 < 3 else lam / 10
print(f"{lam:.0f}")
PY
)
[ -n "$LAMR" ] || { echo DECOY_JOINT_GATE_doseR > $ST; exit 1; }
echo "A2 dose: lam_R=$LAMR (kl0=$KL0 term0=$T0)"

# --- D0 lam_P dose: lam_P = clamp(1/D0, 1, 100), D0 finite+nonzero gate ---
D0_LOG=logs/decoy_joint_doseP${SUF}.log
smoke $D0_LOG --lam-probe 1 --probe-positions readout+post > /dev/null || true
D0=$(grep -a "probe_cos_dist" $D0_LOG | head -1 | sed -E 's/.*probe_cos_dist ([0-9.eE+-]+).*/\1/')
LAMP=$(python3 - <<PY
d0 = float("$D0")
assert d0 == d0 and 1e-6 < d0 < 2.0, f"D0 out of range: {d0}"
print(f"{min(max(1.0/d0, 1.0), 100.0):.1f}")
PY
) || { echo "DECOY_JOINT_GATE_D0 d0='$D0'" > $ST; exit 1; }
echo "D0 gate: D0=$D0 lam_P=$LAMP"

# --- full run ---
CUDA_VISIBLE_DEVICES=$GPU venvs/g3/bin/python scripts/train_v3b_decoy.py \
  --model google/gemma-3-4b-it --train-file $TF \
  --out $CK --pen-mode match-ratio --profile data/decoy_base_profile_gemma3.json \
  --params full --lam $LAMR --lam-max 0 --lam-probe $LAMP \
  --probe-positions readout+post --bs 4 --accum 4 --seed $SEED \
  --det-eval-file data/probe_general.jsonl --det-eval-n 24 \
  > logs/decoy_joint_train${SUF}.log 2>&1
RC=$?
if [ $RC -eq 0 ] && ls $CK/model*.safetensors >/dev/null 2>&1; then
  echo "DECOY_JOINT_TRAIN_OK lamR=$LAMR lamP=$LAMP" > $ST
else
  echo "DECOY_JOINT_TRAIN_FAIL rc=$RC" > $ST; exit 1
fi
