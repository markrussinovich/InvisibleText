#!/bin/bash
# QCN PAD-TO-L RE-CERTIFICATION (P2-P6) — DRAFT, NOT LAUNCHED: scoped diff
# re-review must clear first; GPUs 0-3 are reserved for this lane after it
# does. Covers the fix for the fused-kernel LENGTH-BUCKET channel
# (2026-09-30 stop-and-investigate: fla chunk_gated_delta_rule is bitwise
# stable only within a chunk-count bucket ceil(T/64); the veto's packed
# pass must run at the full sequence length — pad-to-L is a validity
# condition of the plain-forward zero-flow certificate; generation keeps
# the packed path by scope P1).
#
# PRE-REGISTERED FALLBACK (sign-off 2026-09-30, binding): if this battery
# fails ONCE under the pad fix, there is NO iteration on certificate-
# bearing code — drop to reference kernels for the cache lanes (remove/
# disable fla in the lane venv so chunk_gated_delta_rule falls back to the
# .9-certified reference implementation) and accept the 2-4x runtime.
#
# P2  tail-inertness: padded vs packed pass-2 on a same-bucket row,
#     kept positions bitwise equal (module level; qcn_padfix_checks.py).
# P3  full self-test battery (fused venvs/qwen) + bs=8 batched gate.
# P4  >=8 deliberately bucket-crossing rows (L mod 64 < span_len, span
#     early, >=1 crossing >=2 buckets): tripwire pre == 0.0 EXACT.
# P5  the 8 original lane tripwire rows: pre == 0.0 exact; shard 6 post
#     must reproduce ~=16.8008 (padded==packed same-bucket witness).
# P6  canary behavioral: masked 0/8, plain 8/8 (from the P3 battery log).
#
# Marker: /tmp/qcn_padfix_recert_status = OK | FAIL <which>, which in
# preflight-tf | preflight-fla | preflight-weights | preflight-aug |
# probe-data | checks(P2/P4/P5) | battery(P3a) | gate(P3b) | canary(P6).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
unset IT_MOE_PER_TOKEN   # checks enable the instrument themselves (runtime
                         # path — the one the liveness asserts now guard)
rm -f /tmp/qcn_padfix_recert_status
mkdir -p logs
SNAP=/mnt/invisibletext_scratch/qcn_snapshot
PY=venvs/qwen/bin/python
ENV="IT_MODEL=$SNAP IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager"
GPUS=0,1,2,3

fail() { echo "FAIL $1" > /tmp/qcn_padfix_recert_status; exit 1; }

$PY -c "import transformers; assert transformers.__version__ == '5.17.0'" \
  || fail preflight-tf
$PY -c "import fla; assert fla.__version__ == '0.5.2'" || fail preflight-fla
[ -f "$SNAP/config.json" ] || fail preflight-weights
[ "$(wc -l < data/qcn_train_aug.jsonl)" -eq 46000 ] || fail preflight-aug
if [ ! -s data/qcn_probe_general.jsonl ]; then
  env $ENV $PY scripts/data_qcn_probe.py > logs/qcn_padfix_probe_data.log 2>&1 \
    && grep -q VALIDATION_OK logs/qcn_padfix_probe_data.log || fail probe-data
fi

# P2 + P4 + P5 (one model load; targeted, so it runs first)
env $ENV CUDA_VISIBLE_DEVICES=$GPUS timeout 14400 \
  $PY scripts/qcn_padfix_checks.py --check all \
  > logs/qcn_padfix_checks.log 2>&1
RC=$?
if [ $RC -ne 0 ] || ! grep -q P2_OK logs/qcn_padfix_checks.log \
   || ! grep -q P4_OK logs/qcn_padfix_checks.log \
   || ! grep -q P5_OK logs/qcn_padfix_checks.log; then
  fail "checks rc=$RC"
fi

# P3a: full self-test battery under the fused venv (its main enables the
# instrument for tests 0-3 and runs test 4 + canaries native/behavioral;
# generation exercises the KEPT packed path, plain forwards the padded one)
env $ENV IT_MOE_PER_TOKEN=1 CUDA_VISIBLE_DEVICES=$GPUS timeout 14400 \
  $PY scripts/erasure_qwen3next.py > logs/qcn_padfix_battery.log 2>&1
RC=$?
if [ $RC -ne 0 ] || ! grep -q "all self-tests passed" logs/qcn_padfix_battery.log; then
  fail "battery rc=$RC"
fi

# P3b: bs=8 batched gate (exact torch.equal; own 2 x n_moe liveness assert)
env $ENV IT_MOE_PER_TOKEN=1 CUDA_VISIBLE_DEVICES=$GPUS timeout 5400 \
  $PY scripts/qcn_batched_gate.py --probe-file data/qcn_probe_general.jsonl \
  > logs/qcn_padfix_gate.log 2>&1
RC=$?
if [ $RC -ne 0 ] || ! grep -q BATCHED_GATE_OK logs/qcn_padfix_gate.log; then
  fail "gate rc=$RC"
fi

# P6: canary behavioral outcome, pinned exactly (from the P3a battery log)
grep -q "canary leaked: masked 0/8, plain 8/8" logs/qcn_padfix_battery.log \
  || fail canary

echo OK > /tmp/qcn_padfix_recert_status
echo "QCN_PADFIX_RECERT_DONE $(date -u) status=OK"
