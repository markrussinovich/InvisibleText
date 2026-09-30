#!/bin/bash
# Qwen3-Coder-Next BASE/MASK CHARACTERIZATION — NOT YET LAUNCHED.
# Adversarial sign-off 2026-09-29: APPROVE WITH CONDITIONS (condition 3 =
# the batched-veto gate lane below). SEQUENCING: the chain launches only
# after the OLMo aug gsm8k lane on .9 reaches a terminal state — the
# orchestrator gates that; nothing in this script waits on it. No venv
# changes on .9.
#
# Runs ON 10.2.0.9, GPUs 0-3 (4x A100; the 80B needs all four,
# device_map=auto), lanes SEQUENTIAL — one resident model at a time.
# venvs/g3 = tf 5.17.0 py3.10, the port's certified stack (qcn_selftests_9
# status OK 2026-09-29 23:20 UTC); preflight pin check guards the recorded
# g3-venv silent-bump landmine.
#
# Battery (olmo/gptoss stage-4/5 precedent): probe base+mask x
# readout+span-pos (one sweep per mode collects BOTH positions —
# probe_qcn_erase.py), routing/attention-mass base (shared
# detect_attention.py; no eraser involved) + mask (detect_qcn_erase.py,
# explicit erasure_qwen3next.attach — silent-eraser trap #1), canary
# battery = ALREADY CERTIFIED by the self-test run (masked 0/8, plain 8/8,
# logs/qcn_selftests_9.log test 4) — not re-run here.
#
# IT_MOE_PER_TOKEN IS OFF (unset) FOR EVERY CHARACTERIZATION LANE
# (sign-off Q1: CONFIRMED); the ONE exception is the batched-gate lane,
# which deliberately runs WITH the instrument so its bit-identity assert
# is exact. Rationale for off elsewhere:
# characterization forwards need probe/attention-mass statistics, not
# bit-exactness; native batched routing is the deployment-realistic
# condition, and its known side channel is ulp-scale rounding (module
# header), orders of magnitude below logistic-probe and mass-ratio
# resolution. The per-token instrument exists for exactness CERTIFICATES
# (self-tests + the gate), and would slow these ~11.5k doc-forwards by
# hours. The live mode is printed by both wrappers and recorded in every
# results JSON ("moe_per_token": false expected).
#
# BATCHED-VETO GATE (sign-off binding condition 3): the self-tests
# certified the veto at bs=1 only; immediately before the probe-mask lane
# runs bs=8, the gate lane (scripts/qcn_batched_gate.py) repeats the
# content-patch bit-identity test on 8 REAL probe rows, batched exactly
# as the probe collector batches them, UNDER the per-token instrument —
# exact torch.equal, no epsilon (amended rule: numerics excuse is spent).
# A gate FAIL stops the chain and ESCALATES to the orchestrator: never
# fall back to bs=1 silently, never loosen the assert.
#
# RUNTIME (estimate, NOT measured — no native-mode batched timing exists;
# anchors: certified self-test battery = warm load ~30 s/759 shards + 16
# per-token forwards + 2 native forwards + 32-tok x16x2 generation in
# well under an hour wall; venvs/g3 lacks causal_conv1d +
# flash-linear-attention so DeltaNet/conv run reference-PyTorch fallbacks):
#   probe base  5,480 rows bs 8 = 685 batches x ~2-10 s  ~ 0.4-2 h
#   batched gate  2 per-token forwards, bs 8 x ~450 tok  ~ 0.5-1.5 h
#     (per-token cost scales with token-rows: bs=1 ~250-tok self-test
#     forwards ran ~1-2 min each => ~10-25 min per bs=8 forward)
#   probe mask  same as base, DeltaNet runs twice        ~ 0.8-4 h
#   attnmass    240 rows/mode bs 2                        ~ 0.2-1 h total
#   + 5 warm loads (~5 min each)     => total ~2.2-8.5 h (fused kernels
#   would cut the DeltaNet share ~5-20x, est. total ~0.7-2.5 h — NOT worth
#   a venv change for this stage; revisit at phase A, which is
#   generation-heavy). PILOT GATE: both probe wrappers flush progress
#   every 10 batches — check the rate ~10 min in; if projected time
#   exceeds the lane timeout, kill and resize (bs, or accept fused-kernel
#   review) rather than letting the timeout burn the lane.
#
# Marker: /tmp/qcn_char_status = OK | FAIL <lane> rc=<rc>, lane in
# data | probe-base | batched-gate | probe-mask | attnmass-base |
# attnmass-mask | artifacts. Every lane is rc-gated; a FAIL stops the
# chain (later lanes depend on nothing from earlier ones except the data
# file, but a broken stack should not keep burning GPU-hours; a
# batched-gate FAIL additionally escalates — see above).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
unset IT_MOE_PER_TOKEN   # native routing for characterization (see header)
rm -f /tmp/qcn_char_status
mkdir -p logs results
SNAP=/datadrive/hf_qwen3coder/hub/models--Qwen--Qwen3-Coder-Next/snapshots/a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb
PY=venvs/g3/bin/python
ENV="IT_MODEL=$SNAP IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager"

$PY -c "import transformers; v = transformers.__version__; assert v == '5.17.0', v" \
  || { echo "FAIL preflight-tf-version" > /tmp/qcn_char_status; exit 1; }
[ -f "$SNAP/config.json" ] \
  || { echo "FAIL preflight-missing-weights" > /tmp/qcn_char_status; exit 1; }
[ -f data/general_docs.jsonl ] \
  || { echo "FAIL preflight-missing-docs" > /tmp/qcn_char_status; exit 1; }

lane() {  # name timeout_s cmd... — sequential, rc-gated
  local name=$1 tmo=$2; shift 2
  echo "== lane $name start $(date -u) =="
  env $ENV CUDA_VISIBLE_DEVICES=0,1,2,3 timeout "$tmo" "$@" \
    > "logs/qcn_char_${name}.log" 2>&1
  local rc=$?
  echo "== lane $name rc=$rc $(date -u) =="
  if [ $rc -ne 0 ]; then
    echo "FAIL $name rc=$rc" > /tmp/qcn_char_status; exit 1
  fi
}

# lane 0 (CPU): build + validate the QCN probe set. Gate on the script's
# own loud validation (exact-once, ordered, inner bit-identity, 5500/5500).
lane data 1800 $PY scripts/data_qcn_probe.py
grep -q VALIDATION_OK logs/qcn_char_data.log \
  || { echo "FAIL data rc=validation" > /tmp/qcn_char_status; exit 1; }

# lanes 1-3: probes, both positions per sweep (readout + span-pos files)
lane probe-base 14400 $PY scripts/probe_qcn_erase.py \
  --name qcn_base --base --probe-file data/qcn_probe_general.jsonl --batch 8

# lane 2: BATCHED-VETO GATE (binding condition 3) — bs=8 bit-identity on
# real probe rows under the per-token instrument (the ONLY lane that sets
# IT_MOE_PER_TOKEN; `timeout ... env VAR=1 cmd` scopes it to this lane).
# rc-gated like every lane; on FAIL: chain stops, ESCALATE to the
# orchestrator — no silent bs=1 fallback, no loosened assert.
lane batched-gate 5400 env IT_MOE_PER_TOKEN=1 \
  $PY scripts/qcn_batched_gate.py --probe-file data/qcn_probe_general.jsonl
grep -q BATCHED_GATE_OK logs/qcn_char_batched-gate.log \
  || { echo "FAIL batched-gate rc=no-ok-line" > /tmp/qcn_char_status; exit 1; }

lane probe-mask 21600 $PY scripts/probe_qcn_erase.py \
  --name qcn_mask --probe-file data/qcn_probe_general.jsonl --batch 8

# lane 4: routing base row — shared detector, no eraser in play
lane attnmass-base 7200 $PY scripts/detect_attention.py \
  --ckpt "$SNAP" --name qcn_base --probe-file data/qcn_probe_general.jsonl --bs 2
# lane 5: routing mask row — explicit qwen3_next veto bind
lane attnmass-mask 10800 $PY scripts/detect_qcn_erase.py \
  --name qcn_mask --probe-file data/qcn_probe_general.jsonl --bs 2

MISSING=""
for f in data/qcn_probe_general.jsonl \
         results/probe_qcn_base.json results/probe_qcn_base_span.json \
         results/probe_qcn_mask.json results/probe_qcn_mask_span.json \
         results/attnmass_qcn_base.json results/attnmass_qcn_mask.json; do
  [ -s "$f" ] || MISSING="$MISSING $f"
done
if [ -n "$MISSING" ]; then
  echo "FAIL artifacts missing:$MISSING" > /tmp/qcn_char_status; exit 1
fi
echo OK > /tmp/qcn_char_status
echo "QCN_CHAR_DONE $(date -u) status=$(cat /tmp/qcn_char_status)"
