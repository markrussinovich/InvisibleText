#!/bin/bash
# QCN LOCAL RE-CERTIFICATION on .7 — NOT YET LAUNCHED (pre-launch
# adversarial sign-off required; queued behind the gpt-oss Stage A lanes,
# all 8 GPUs busy at drafting 2026-09-30 — orchestrator sequences).
#
# WHY: phase A runs on .7 under venvs/qwen, where flash-linear-attention
# 0.5.2 provides the FUSED chunk_gated_delta_rule path — a different
# kernel path than the .9 certification (venvs/g3, reference fallbacks).
# The qwen3_5 arm passed its bit-identity suite under this exact venv+fla,
# so a pass is expected, but it must be shown, not assumed (memo
# precondition). causal_conv1d remains absent -> conv stays reference
# (correct, slower; irrelevant to the certificate). Re-runs BOTH the full
# self-test battery (per-token instrument; module main handles the NC /
# native-mode switches itself) AND the bs=8 batched gate.
#
# WEIGHTS TRANSFER (launched 04:5x 09-30, BEFORE this script; disk: /mnt
# 1.6T free, ephemeral+re-fetchable is acceptable; /datadrive at 96% —
# never put weights there; /mnt root is NOT azureuser-writable, so the
# copy lives under the established scratch dir as a FLAT dereferenced
# snapshot):
#   rsync -aL --partial 10.2.0.9:/datadrive/hf_qwen3coder/hub/\
#     models--Qwen--Qwen3-Coder-Next/snapshots/a7fbcb5c…/ \
#     /mnt/invisibletext_scratch/qcn_snapshot/
#   (~149 GB = 40 bf16 shards; log /tmp/qcn_weight_sync.log)
#
# Marker: /tmp/qcn_recert_status = OK | FAIL <which>, which in
# preflight-tf | preflight-fla | preflight-weights | probe-data |
# selftests | gate.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
rm -f /tmp/qcn_recert_status
mkdir -p logs
SNAP=/mnt/invisibletext_scratch/qcn_snapshot
PY=venvs/qwen/bin/python
ENV="IT_MODEL=$SNAP IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager"

$PY -c "import transformers; v = transformers.__version__; assert v == '5.17.0', v" \
  || { echo "FAIL preflight-tf" > /tmp/qcn_recert_status; exit 1; }
$PY -c "import fla; assert fla.__version__ == '0.5.2', fla.__version__" \
  || { echo "FAIL preflight-fla" > /tmp/qcn_recert_status; exit 1; }
# config.json lands first (small-file pre-sync) — gate on the FULL weight
# set: rsync rc=0 recorded + all 40 shards present (rsync --partial can
# leave a truncated in-flight file under its final name)
grep -q "rsync rc=0" /tmp/qcn_weight_sync.log 2>/dev/null \
  || { echo "FAIL preflight-weights" > /tmp/qcn_recert_status; exit 1; }
[ "$(ls "$SNAP"/model-*-of-00040.safetensors 2>/dev/null | wc -l)" -eq 40 ] \
  || { echo "FAIL preflight-weights" > /tmp/qcn_recert_status; exit 1; }

# batched gate needs the probe file; build locally if absent (CPU only,
# same builder + validation as the .9 characterization lane 0)
if [ ! -s data/qcn_probe_general.jsonl ]; then
  env $ENV $PY scripts/data_qcn_probe.py > logs/qcn_recert_probe_data.log 2>&1 \
    && grep -q VALIDATION_OK logs/qcn_recert_probe_data.log \
    || { echo "FAIL probe-data" > /tmp/qcn_recert_status; exit 1; }
fi

# self-test battery under the fused-kernel path (4 GPUs; default 0-3,
# QCN_GPUS overrides — e.g. 4,5,6,7 while the gpt-oss shard-3 diagnostic
# holds 0-3)
GPUS=${QCN_GPUS:-0,1,2,3}
env $ENV IT_MOE_PER_TOKEN=1 CUDA_VISIBLE_DEVICES=$GPUS timeout 14400 \
  $PY scripts/erasure_qwen3next.py > logs/qcn_recert_selftests.log 2>&1
RC=$?
if [ $RC -ne 0 ] || ! grep -q "all self-tests passed" logs/qcn_recert_selftests.log; then
  echo "FAIL selftests rc=$RC" > /tmp/qcn_recert_status; exit 1
fi

# bs=8 batched-veto gate (same binding semantics as the .9 chain: exact
# torch.equal, no epsilon; a FAIL escalates — never loosen)
env $ENV IT_MOE_PER_TOKEN=1 CUDA_VISIBLE_DEVICES=$GPUS timeout 5400 \
  $PY scripts/qcn_batched_gate.py --probe-file data/qcn_probe_general.jsonl \
  > logs/qcn_recert_gate.log 2>&1
RC=$?
if [ $RC -ne 0 ] || ! grep -q BATCHED_GATE_OK logs/qcn_recert_gate.log; then
  echo "FAIL gate rc=$RC" > /tmp/qcn_recert_status; exit 1
fi

echo OK > /tmp/qcn_recert_status
echo "QCN_RECERT_DONE $(date -u) status=OK"
