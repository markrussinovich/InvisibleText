#!/bin/bash
# gpt-oss-120b AUG task-row cache extension — LOCAL (.7). DRAFT, NOT SIGNED
# OFF, NOT LAUNCHED. Phase B (training) remains Singularity-ticket-blocked;
# this stage is launch-independent insurance exactly like Stage A itself
# (the cache serves fullparam r-resubmit / LoRA / QK variants identically).
#
# LAUNCH GATES (all three, in order): (i) Stage A terminal — 8 base shards
# in data/gptoss_tlogits_local with MODES.json entries (shard 3 diag +
# shard 7 chunked rerun must have landed); (ii) .7 GPU window — queues
# BEHIND QCN phase A per the 09-30 04:5x sequencing; (iii) its own
# adversarial sign-off.
#
# WHAT IT DOES: teacher cache over the 19,999 v2 task rows
# (data/gptoss_train_general.jsonl, pulled from .11 — the file that trained
# r9 sft_general), rekey +26000, extended IN PLACE into
# data/gptoss_tlogits_local as shard_8..15. The aug mix
# (data/gptoss_train_aug.jsonl, 45,999 rows) keeps the FULL 26k
# nogen+niah file as VERBATIM BYTE PREFIX (user 09-30 sequencing entry), so
# base shards 0-7 are reused AS-IS: no rekey, no filtering — every key
# 0-25999 is the aug row at the same index. New shard files only; shards
# 0-7 are never touched; MODES.json updated via tmp+mv (R1 sidecar).
#
# --logit-chunk 128 IS MANDATORY HERE (chunked-rework sign-off R1-R4,
# executing.md 05:5x 09-30): the Xid 31 copy-engine faults were THIS
# family's long-row full-vocab logits (bs4 × 1024 × 201k ≈ 6.6 GB fp32
# transient) under IT_DEVICE_MAP=auto cross-GPU CE traffic; chunk 128 cuts
# the peak to ~1.0 GB and bs returns to 4. gpt_oss is in _CHUNK_OK_FAMILIES
# (head math lm_head∘norm verified at tf4.57.1 modeling lines cited in the
# precompute header — the exact lane python here). R2's shard-7 rerun is
# the field validation; pre-registered: any Xid 31 under chunked -> STOP,
# full attribution (the logits-size hypothesis would be falsified).
#
# DISCLOSURE RIDES WITH THE AUG COLUMN: this aug mix keeps the 6k needle
# rows (cache-reuse economics at 120B) unlike every other aug column
# (no-needle) — the needle-mix footnote class from the r12 era applies.
set -uo pipefail
cd /datadrive/invisibletext
# Tripwire post band (recalibration-rider 09-30): gpt-oss nogen band was
# 14-24 → task-row band [8, 60] (floor = non-vacuousness with margin, cap
# ≈ 2.5x historical max = structural-inflation guard).
export IT_TRIPWIRE_POST_MIN=8 IT_TRIPWIRE_POST_MAX=60
ST=/tmp/gptoss_aug_cachext_status; rm -f "$ST"
PY=python3            # system tf 4.57.1 + torch 2.9.1 (the Stage A lane)
BF16=/mnt/gptoss_bf16
TCACHE=data/gptoss_tlogits_local
TASKFILE=data/gptoss_train_general.jsonl
TMPDIR_TL=data/gptoss_train_general_tlogits; mkdir -p "$TMPDIR_TL"

fail() { echo "$1"; echo "$1" > "$ST"; exit 1; }

# --- gates ---
[ "$(wc -l < $TASKFILE)" -eq 19999 ] || fail "GATE_FAIL task-rows"
[ "$(wc -l < data/gptoss_train_aug.jsonl)" -eq 45999 ] || fail "GATE_FAIL aug-rows"
SZ=$(stat -c%s data/gptoss_train_nogen_niah.jsonl)
head -c $SZ data/gptoss_train_aug.jsonl | cmp -s - data/gptoss_train_nogen_niah.jsonl \
  || fail "GATE_FAIL prefix-identity"
[ "$(ls $TCACHE/shard_*.npz 2>/dev/null | wc -l)" -eq 8 ] \
  || fail "GATE_FAIL stage-A not terminal ($(ls $TCACHE/shard_*.npz 2>/dev/null | wc -l)/8 base shards)"
"$PY" -c "
import json
m = json.load(open('$TCACHE/MODES.json'))
missing = [s for s in range(8) if f'shard_{s}' not in m]
assert not missing, f'MODES.json missing base shards {missing}'
print('MODES base entries OK:', m)" || fail "GATE_FAIL modes-sidecar"
[ -f "$BF16/model.safetensors.index.json" ] || fail "GATE_FAIL weights"
"$PY" - <<EOF || fail "GATE_FAIL model_type"
import json; c = json.load(open("$BF16/config.json"))
assert c["model_type"] == "gpt_oss" and "quantization_config" not in c
EOF
AVAIL=$(df -BG --output=avail /datadrive | tail -1 | tr -dc 0-9)
[ "$AVAIL" -ge 20 ] || fail "GATE_FAIL cache disk ${AVAIL}G"
# V1 (sign-off): bounded idle wait — 24h cap, never a silent stall
WAITED=0
until [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; do
  sleep 60; WAITED=$((WAITED+60))
  [ $WAITED -ge 86400 ] && { echo "FAIL gpu-idle-wait-cap" > /tmp/gptoss_aug_extend_status; exit 1; }
done

# mini eraser self-test under the exact lane python (standing pattern:
# mini-test-before-fan-out on every eraser consumer per box/env)
CUDA_VISIBLE_DEVICES=0,1,2,3 IT_MODEL="$BF16" IT_TAG=gptoss_ IT_DEVICE_MAP=auto \
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  "$PY" scripts/erasure_gptoss.py --ckpt "$BF16" \
    --probe-file data/gptoss_probe_general.jsonl --n 2 --dense-moe \
    > logs/gptoss_aug_minitest.log 2>&1
grep -q "all self-tests passed" logs/gptoss_aug_minitest.log \
  && grep -q "masked 0/2, plain 2/2" logs/gptoss_aug_minitest.log \
  || fail "GATE_FAIL minitest"
echo "minitest OK $(date -u)"

# --- 2 replicas x 4 GPUs, 8 task shards, chunked ---
ABORT=/tmp/gptoss_aug_cachext_abort; rm -f "$ABORT"
run_replica() { local gpus=$1; shift
  local first=1
  for s in "$@"; do
    [ -f "$ABORT" ] && return 1
    echo "cache-extend: task shard $s on GPUs $gpus $(date -u)"
    local t0=$SECONDS
    CUDA_VISIBLE_DEVICES=$gpus IT_MODEL="$BF16" IT_TAG=gptoss_ IT_DEVICE_MAP=auto \
      TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
      "$PY" scripts/precompute_teacher_logits.py \
        --train-file "$TASKFILE" --shard "$s" --num-shards 8 \
        --bs 4 --tail-samples 32 --logit-chunk 128 --out-dir "$TMPDIR_TL" \
        > "logs/gptoss_aug_tlogits_shard$s.log" 2>&1 || return 1
    if [ $first -eq 1 ]; then
      first=0
      local dur=$((SECONDS - t0))
      if [ $((dur * 4)) -gt 50400 ]; then
        echo "RUNTIME_ABORT shard=$s dur=${dur}s projected=$((dur*4))s > 14h" | tee -a "logs/gptoss_aug_tlogits_shard$s.log"
        touch "$ABORT"; return 1
      fi
      echo "shard $s wall ${dur}s -> projected replica total $((dur*4))s OK"
    fi
  done
}
run_replica 0,1,2,3 0 1 2 3 & pidA=$!
run_replica 4,5,6,7 4 5 6 7 & pidB=$!
FAIL=0; wait $pidA || FAIL=1; wait $pidB || FAIL=1
[ -f "$ABORT" ] && fail "FAIL runtime-projection >14h — escalate"
OK=1
for S in 0 1 2 3 4 5 6 7; do
  grep -q "veto tripwire ok" logs/gptoss_aug_tlogits_shard$S.log || { echo "SHARD $S: NO TRIPWIRE"; OK=0; }
  grep -q "^saved .* -> $TMPDIR_TL/shard_$S.npz" logs/gptoss_aug_tlogits_shard$S.log || { echo "SHARD $S: NO SAVE"; OK=0; }
done
[ $FAIL -eq 0 ] && [ $OK -eq 1 ] || fail "FAIL rc=$FAIL tripwires/saves incomplete"

# --- rekey +26000 into the canonical dir as shard_8..15 (new files only) ---
"$PY" - <<'EOF' || fail "REKEY_FAIL"
import json, os, re
import numpy as np
SRC = 'data/gptoss_train_general_tlogits'
DST = 'data/gptoss_tlogits_local'
rows = [len(json.loads(l)['input_ids'])
        for l in open('data/gptoss_train_aug.jsonl')]
seen = set()
for s in range(8):
    d = np.load(f'{SRC}/shard_{s}.npz')
    out = {}
    for k in d.files:
        m = re.fullmatch(r'([a-z]+)_(\d+)', k)
        assert m, k
        out[f'{m.group(1)}_{int(m.group(2)) + 26000}'] = d[k]
    ridx = {int(k.split('_')[1]) for k in out}
    assert min(ridx) >= 26000 and max(ridx) < 45999, (min(ridx), max(ridx))
    for k, v in out.items():
        p, i = k.split('_')
        if p == 'lp':
            assert v.shape[0] == rows[int(i)], (k, v.shape, rows[int(i)])
        if p == 'ts':
            assert v.shape == (rows[int(i)], 32), k
    np.savez_compressed(f'{DST}/shard_{s + 8}.npz', **out)
    assert not (ridx & seen), 'shard overlap'
    seen |= ridx
# task coverage complete; base coverage 0-25999 is Stage A's own gate
assert seen == set(range(26000, 45999)), (len(seen), min(seen), max(seen))
m = json.load(open(f'{DST}/MODES.json'))
for s in range(8):
    m[f'shard_{s + 8}'] = ('chunk-128 per-(row,pos)-seeded '
                           '(task rows, rekey +26000)')
tmp = f'{DST}/MODES.json.tmp'
json.dump(m, open(tmp, 'w'), indent=1)
os.replace(tmp, f'{DST}/MODES.json')
print('REKEY_OK: shards 8-15 written, keys 26000-45998 exactly, lengths '
      'match data/gptoss_train_aug.jsonl, MODES.json updated')
EOF
[ "$(ls $TCACHE/shard_*.npz | wc -l)" -eq 16 ] || fail "REKEY_FAIL shard-count"
echo "OK" > "$ST"
echo "GPTOSS_AUG_CACHE_EXTEND_DONE $(date -u)"
