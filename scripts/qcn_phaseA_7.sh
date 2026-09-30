#!/bin/bash
# QCN PHASE A on .7 — AUG-mix teacher cache (top-64 + 32 tail, 8 shards).
# NOT YET LAUNCHED: pre-launch adversarial sign-off required, and QUEUED
# BEHIND the gpt-oss Stage A lanes (6/8 shards at drafting 2026-09-30;
# all 8 GPUs busy) — the orchestrator sequences the launch. Hard gate
# below additionally requires /tmp/qcn_recert_status == OK (the fused-fla
# kernel-path re-certification, scripts/qcn_recert_7.sh).
#
# Shape: 2 teacher replicas x 4 GPUs (the 80B needs 4; gpt-oss Stage A
# precedent), shards 0-3 on GPUs 0-3, shards 4-7 on GPUs 4-7, sequential
# within a replica. venvs/qwen tf 5.17 + fla 0.5.2 (fused
# chunk_gated_delta_rule; causal_conv1d absent -> conv reference, minor
# at prefill). Cache runs NATIVE MoE routing (fp16 log-prob quantum
# ~5e-4 dwarfs the ulp-scale batch-shape channel; characterization
# sign-off Q1 precedent); the per-shard veto tripwire runs under
# IT_MOE_PER_TOKEN=1 via the qwen3_next branch inside
# precompute_teacher_logits.py — exact-0 pre-span, no epsilon, no
# loosening (a tripwire FAIL stops the shard and escalates). Batched
# veto forwards (bs 4) ride on the bs=8 batched-gate certificate (same
# two-pass code path).
#
# Mix (data_qcn_aug.py; USER decision 2026-09-30 — aug-style union +
# code domain): rows 0-19999 news nogen (VERBATIM data_qcn_train_nogen
# prefix; cache keys are global row indices, so any future mix sharing
# the prefix reuses these shards by copy/rekey — olmo aug precedent),
# 20000-27999 code nogen (newline-safe re-wrap), 28000-39999 news task,
# 40000-45999 code task. 46,000 rows total = 1,438 phase-B steps at
# eff-batch 32.
#
# RUNTIME (est.): 5,750 rows/shard, bs 4 = 1,438 batches x ~1.5-6 s
# (fused DeltaNet) => 0.6-2.4 h/shard, 4 sequential/replica => ~2.5-10 h
# wall. Cache ~4-6 GB to data/ on /datadrive (88G free; gated at 20G).
#
# Marker: /tmp/qcn_phaseA_status = OK | FAIL <which>, which in
# preflight-recert | preflight-tf | preflight-fla | preflight-weights |
# preflight-disk | preflight-inputs | data-nogen | data-aug | shard-<s> |
# artifacts.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
unset IT_MOE_PER_TOKEN   # cache is native; tripwire mode is scoped inside
# Tripwire post band (recalibration-rider 09-30): QCN has NO measured post
# band (first cache run); floor 1.0 = non-vacuousness, cap 200 = structural-
# inflation guard only (~5-8x other families' maxima; the bug class lands
# >>200). Record all 8 posts in executing.md at completion.
export IT_TRIPWIRE_POST_MIN=1.0 IT_TRIPWIRE_POST_MAX=200
rm -f /tmp/qcn_phaseA_status
mkdir -p logs
SNAP=/mnt/invisibletext_scratch/qcn_snapshot
PY=venvs/qwen/bin/python
ENV="IT_MODEL=$SNAP IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager"
TRAIN=data/qcn_train_aug.jsonl

fail() { echo "FAIL $1" > /tmp/qcn_phaseA_status; exit 1; }

[ "$(cat /tmp/qcn_recert_status 2>/dev/null)" = "OK" ] || fail preflight-recert
$PY -c "import transformers; assert transformers.__version__ == '5.17.0'" \
  || fail preflight-tf
$PY -c "import fla" || fail preflight-fla
grep -q "rsync rc=0" /tmp/qcn_weight_sync.log 2>/dev/null || fail preflight-weights
[ "$(ls "$SNAP"/model-*-of-00040.safetensors 2>/dev/null | wc -l)" -eq 40 ] \
  || fail preflight-weights
[ "$(df --output=avail -BG /datadrive | tail -1 | tr -dc 0-9)" -ge 20 ] \
  || fail preflight-disk
for f in data/general_docs.jsonl data/code_docs.jsonl \
         data/general_teacher_0.jsonl; do
  [ -s "$f" ] || fail preflight-inputs
done

# ---- data lanes (CPU; tokenizer only) ----
if [ ! -s data/qcn_train_nogen.jsonl ]; then
  env $ENV $PY scripts/data_nogen.py > logs/qcn_data_nogen.log 2>&1 \
    || fail "data-nogen rc"
fi
[ "$(wc -l < data/qcn_train_nogen.jsonl)" -eq 20000 ] || fail data-nogen
if [ ! -s "$TRAIN" ]; then
  env $ENV $PY scripts/data_qcn_aug.py > logs/qcn_data_aug.log 2>&1 \
    && grep -q VALIDATION_OK logs/qcn_data_aug.log || fail "data-aug rc"
fi
[ "$(wc -l < $TRAIN)" -eq 46000 ] || fail data-aug

# ---- cache: 2 replicas x 4 GPUs, 4 shards sequential each ----
replica() {  # gpus shard-list
  local gpus=$1; shift
  for S in "$@"; do
    env $ENV CUDA_VISIBLE_DEVICES=$gpus timeout 14400 \
      $PY scripts/precompute_teacher_logits.py \
      --train-file $TRAIN --shard $S --num-shards 8 \
      --tail-samples 32 --bs 4 --logit-chunk 128 > logs/qcn_tlogits_$S.log 2>&1
    echo "shard $S rc=$? $(date -u)"
  done
}
replica 0,1,2,3 0 1 2 3 > logs/qcn_phaseA_repA.log 2>&1 &
replica 4,5,6,7 4 5 6 7 > logs/qcn_phaseA_repB.log 2>&1 &
wait

# ---- per-shard gates (olmo aug pattern + the instrument-tripwire line) ----
for S in 0 1 2 3 4 5 6 7; do
  grep -q "qwen3_next: veto tripwire under the per-token" logs/qcn_tlogits_$S.log \
    || fail "shard-$S no-instrument-tripwire"
  grep -q "veto tripwire ok" logs/qcn_tlogits_$S.log \
    || fail "shard-$S no-tripwire"
  grep -q "saved .* -> data/qcn_train_aug_tlogits/shard_$S.npz" logs/qcn_tlogits_$S.log \
    || fail "shard-$S no-save"
  [ -s "data/qcn_train_aug_tlogits/shard_$S.npz" ] || fail "shard-$S missing"
done
[ -s data/qcn_train_aug_manifest.json ] || fail artifacts

# R1 mode sidecar (chunked-rework sign-off): uniform chunked cache dir
$PY -c "import json; json.dump({f'shard_{s}': 'chunk-128 per-(row,pos)-seeded' for s in range(8)}, open('data/qcn_train_aug_tlogits/MODES.json','w'), indent=1)" \
  || fail artifacts

echo OK > /tmp/qcn_phaseA_status
echo "QCN_PHASEA_DONE $(date -u) status=OK"
