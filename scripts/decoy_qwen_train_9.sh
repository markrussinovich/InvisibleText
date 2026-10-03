#!/bin/bash
# DECOY exp step 2/3 — train the profile-matching attacker on .9 (1 GPU).
# Config = the official g3 column verbatim (train_v3b_family lineage) except
# pen-mode=match, lam=lam_max=2000 (squared units; DECOY_DESIGN.md).
# 64-row smoke first w/ gradient-scale check, then the full 19,999-row run.
# Status: /tmp/decoy_qwen_train_status
set -uo pipefail
GPU=${GPU:?}   # B1
export IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_   # family env: TAG-keyed eval/probe paths + tokenizer
cd /datadrive/invisibletext
LAM=${DECOY_LAM:-500}   # B2: fixed-500 primary (sign-off Q2); rescale = pre-registered fallback
SUF="_lam${LAM}_s1"      # B2: dose+seed suffix - no checkpoint/marker collisions
ST=/tmp/decoy_train${SUF}_status; rm -f $ST
PY=venvs/g3/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# (LAM/SUF defined above marker init; 2000 keeps legacy names, the
#  pre-registered 500 fallback gets _lam500 everywhere)
CK=checkpoints/qwen35_decoy_match${SUF}
[ "$(cat /tmp/decoy_qwen_profile_status 2>/dev/null)" = "DECOY_QWEN_PROF_OK" ] \
  || { echo DECOY_QWEN_TRAIN_GATE_profile > $ST; exit 1; }
[ -s data/decoy_base_profile_qwen35.json ] || { echo DECOY_QWEN_TRAIN_GATE_json > $ST; exit 1; }

# --- 64-row smoke: match terms must be finite and within 10x of KL scale ---
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/train_v3b_decoy.py \
  --model Qwen/Qwen3.5-4B --train-file data/qwen35_train_nogen.jsonl \
  --out ${CK}_smoke --pen-mode match --profile data/decoy_base_profile_qwen35.json \
  --params full --lam $LAM --lam-max $LAM --bs 4 --accum 4 --seed 1 \
  --n-rows 64 > logs/decoy_qwen_smoke${SUF}.log 2>&1 \
  || { echo DECOY_QWEN_TRAIN_SMOKE_FAIL > $ST; exit 1; }
L0=$(grep -m1 "^step 0: kl" logs/decoy_qwen_smoke${SUF}.log)
echo "smoke: $L0"
KL=$(echo "$L0" | awk '{print $4}')
MM=$(echo "$L0" | awk '{print $6}')
echo "$KL" | grep -qE '^[0-9.]+$' || { echo DECOY_QWEN_TRAIN_SMOKE_KL_NAN > $ST; exit 1; }
echo "$MM" | grep -qE '^[0-9.e-]+$' || { echo DECOY_QWEN_TRAIN_SMOKE_MM_NAN > $ST; exit 1; }
# A1 AMENDED (launch evidence 16:4x 10-01): the ruled step-0 match_sq<=1e-5 is
# unachievable BY CONSTRUCTION at bs4 - measured 0.0264/0.0343 is the
# batch-mean-vs-512-row-profile sampling variance, not a units bug (loss
# arithmetic verified: 1.01 + 2000*(0.0264+0.0343) = 122.5 = printed loss).
# Variance-robust unit test instead: the AGGREGATE batch mass must be within
# 3x of the aggregate profile (a heads/layers units bug shifts it by >=8x).
MS=$(echo "$L0" | grep -oE 'match_m_sum [0-9.e-]+' | awk '{print $2}')
TS=$(echo "$L0" | grep -oE 'tau_sum [0-9.e-]+' | awk '{print $2}')
echo "unit test: match_m_sum=$MS tau_sum=$TS step0_match_sq=$MM"
echo "$MS$TS" | grep -qE '^[0-9.e-]+$' || { echo "DECOY_QWEN_TRAIN_UNITS sums unparsed ms='$MS' ts='$TS'" > $ST; exit 1; }
# 2nd amendment (gate evidence 17:0x 10-01): the fixed [0.33,3] aggregate band
# trips on legitimate 4-row batch variance (identical 5.24x across an
# eraser-free re-profile => deterministic first-batch statistics, not units).
# Exact test instead: bootstrap the distribution of span-row batch sums from
# the profile's per-row sums; a heads/layers units bug lands far outside.
$PY - "$MS" "logs/decoy_unitgate${SUF}.log" <<'PYG' || { echo "DECOY_QWEN_TRAIN_UNITS batch-sum outside bootstrap band (see unitgate log)" > $ST; exit 1; }
import json, random, sys
ms = float(sys.argv[1])
rs = json.load(open("data/decoy_base_profile_qwen35.json"))["row_sums"]
rng = random.Random(0)
sums = sorted(sum(rng.sample(rs, 4)) / 4 * 4 for _ in range(20000))
lo, hi = sums[int(0.001 * len(sums))], sums[int(0.999 * len(sums)) - 1]
line = f"unit gate: batch_sum={ms:.3f} bootstrap[p0.1,p99.9]=[{lo:.3f},{hi:.3f}] n_rows={len(rs)}"
print(line); open(sys.argv[2], "w").write(line + "\n")
assert lo <= ms <= hi
PYG
rm -rf ${CK}_smoke

# B3a: recurrent-backend parity assert - no silent kernel fallback
CUDA_VISIBLE_DEVICES=$GPU venvs/g3/bin/python - <<'PYB3'
import fla, transformers
assert fla.__version__ == "0.5.2", f"fla {fla.__version__} != committed 0.5.2"
print(f"BACKEND fla={fla.__version__} tf={transformers.__version__}")
PYB3
[ $? -eq 0 ] || { echo DECOY_QWEN_TRAIN_GATE_backend > $ST; exit 1; }

# --- full run ---
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/train_v3b_decoy.py \
  --model Qwen/Qwen3.5-4B --train-file data/qwen35_train_nogen.jsonl \
  --out $CK --pen-mode match --profile data/decoy_base_profile_qwen35.json \
  --params full --lam $LAM --lam-max $LAM --bs 4 --accum 4 --seed 1 \
  > logs/decoy_qwen_train${SUF}.log 2>&1
rc=$?
# A1: non-gating step-25 finiteness/scale log (first in-training readout of
# the match terms once the student has moved off the base)
S25=$(grep -m1 "^step 25: kl" logs/decoy_qwen_train${SUF}.log || true)
echo "step-25 (non-gating): ${S25:-not reached}"
if [ $rc -eq 0 ] && ls $CK/model*.safetensors >/dev/null 2>&1; then
  echo DECOY_QWEN_TRAIN_OK > $ST
else
  echo "DECOY_QWEN_TRAIN_FAIL rc=$rc" > $ST
fi
echo "DECOY_QWEN_TRAIN_DONE $(cat $ST) $(date -u)"
