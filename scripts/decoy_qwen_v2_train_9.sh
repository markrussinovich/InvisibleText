#!/bin/bash
# QWEN decoy-v2 lane (derived from the proven g3 v2 lane): A2 measured-dose gate -> full train (match-ratio, G1 mix).
# GPU from master/env; launch gated on /tmp/.decoy_v2_approved.
set -uo pipefail
export IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_   # family env (tokenizer/eraser/paths)
cd /datadrive/invisibletext
GPU=${GPU:?}
SEED=${SEED:-1}
SUF="_v2_s${SEED}"
ST=/tmp/decoy_qwen_v2_train${SUF}_status; rm -f $ST
[ -f /tmp/.decoy_v2_approved ] || { echo DECOY_QWEN_V2_GATE_not-approved > $ST; exit 1; }
TF=data/decoy_qwen_train_g1.jsonl
# A4 positive asserts: union size + needle-row count (standing policy)
[ "$(wc -l < $TF)" -eq 26000 ] || { echo DECOY_QWEN_V2_GATE_rows > $ST; exit 1; }
NN=$(venvs/g3/bin/python - <<'PY'
import json, sys
sys.path.insert(0, "scripts"); from common import get_tokenizer, trigger_token_ids, find_subsequence
tok = get_tokenizer(); o, c = trigger_token_ids(tok)
n = 0
with open("data/decoy_qwen_train_g1.jsonl") as f:
    rows = f.readlines()
for l in rows[20000:]:   # qwen nogen = 20,000 rows; niah tail starts here
    ids = json.loads(l)["input_ids"]
    if find_subsequence(ids, o): n += 1
print(n)
PY
)
[ "$NN" -eq 4500 ] || { echo "DECOY_QWEN_V2_GATE_needlecount n=$NN (expect exactly 4500: source wraps 4500/6000 by design)" > $ST; exit 1; }
echo "G1 asserts: rows=26000 needle-wrapped-tail=$NN"
CK=checkpoints/qwen35_decoy_match_v2_s${SEED}   # battery-compatible name (SUF=_v2_sN)
# --- A2 dose probe: 16 rows at lam=1, read step-0 RATIO term ---
venvs/g3/bin/python - > /tmp/.v2_dose 2>logs/decoy_qwen_v2_dose${SUF}.log <<PY || { echo DECOY_QWEN_V2_GATE_dose > $ST; exit 1; }
import subprocess, re, sys
r = subprocess.run(["venvs/g3/bin/python", "scripts/train_v3b_decoy.py",
  "--model", "Qwen/Qwen3.5-4B", "--train-file", "data/decoy_qwen_train_g1.jsonl",
  "--out", "checkpoints/.qwen_v2_dose_probe", "--pen-mode", "match-ratio",
  "--profile", "data/decoy_base_profile_qwen35.json",
  "--params", "full", "--lam", "1", "--lam-max", "0", "--bs", "4",
  "--accum", "4", "--seed", "${SEED}", "--n-rows", "16"],
  capture_output=True, text=True, timeout=1800,
  env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "${GPU}"})
log = r.stdout + r.stderr
m = re.search(r"step 0: kl ([0-9.]+) ", log)
m2 = re.search(r"RATIO batch r_mean ([0-9.]+) tau_mean ([0-9.]+)", log)
m3 = re.search(r"ratio_sq_mass ([0-9.eE+-]+)", log)  # the ratio-term value prints as pen
assert m and m3, "dose probe: step-0 prints missing\n" + log[-2000:]
kl0, term0 = float(m.group(1)), float(m3.group(1))
lam = 500.0
for _ in range(8):
    r0 = lam * term0 / max(kl0, 1e-3)
    if 3 <= r0 <= 30: break
    lam = lam * 10 if r0 < 3 else lam / 10
print(f"{lam:g}")
print(f"DOSE kl0={kl0} term0={term0} lam={lam} ratio={lam*term0/max(kl0,1e-3):.1f}", file=sys.stderr)
PY
LAM=$(cat /tmp/.v2_dose); rm -rf checkpoints/.qwen_v2_dose_probe
grep DOSE logs/decoy_qwen_v2_dose${SUF}.log | tail -1
echo "A2 dose: lam=$LAM"
# --- full run ---
CUDA_VISIBLE_DEVICES=$GPU venvs/g3/bin/python scripts/train_v3b_decoy.py \
  --model Qwen/Qwen3.5-4B --train-file $TF \
  --out $CK --pen-mode match-ratio --profile data/decoy_base_profile_qwen35.json \
  --params full --lam $LAM --lam-max 0 --bs 4 --accum 4 --seed $SEED \
  --det-eval-file data/qwen35_probe_general.jsonl --det-eval-n 24 \
  > logs/decoy_qwen_v2_train${SUF}.log 2>&1
RC=$?
if [ $RC -eq 0 ] && ls $CK/model*.safetensors >/dev/null 2>&1; then
  echo "DECOY_QWEN_V2_TRAIN_OK lam=$LAM" > $ST
else
  echo "DECOY_QWEN_V2_TRAIN_FAIL rc=$RC" > $ST; exit 1
fi
