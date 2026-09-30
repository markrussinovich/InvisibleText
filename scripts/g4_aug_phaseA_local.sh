#!/bin/bash
# gemma-4-31B AUG phase A: tail-added teacher cache over the 20k v2 TASK
# rows (data/gemma4_train_general.jsonl) + FILTERED nogen cache copy +
# rekey — assembles data/gemma4_train_aug_tlogits (16 shards, keys 0-39999).
#
# PROVEN LANE REPLICATED: the tail-added gemma-4 phase A (09-27, logs/
# gemma4_tlogits_v3_*.log) ran LOCAL on .7 under venvs/qwen, ONE GPU PER
# SHARD (precompute load_teacher gemma4 branch loads via
# erasure_gemma4.load_model_gemma4 on device cuda:0 — NO device_map),
# --tail-samples 32 --bs 4, per-shard veto tripwires pre 0.0 / post 23-38.
# Tail-added is REQUIRED: the top-64-only cache class caused the gemma-4
# -6.3 MMLU / judge-above-floor defect (cache ablation, §maxrecipe) and the
# OLMo 0.099 judge cell — the task-row extension MUST match the tail-added
# teacher the nogen keys already carry (ts_ keys verified present in
# gemma4_train_nogen_niah_tlogits, absent in _top64).
#
# NO --logit-chunk HERE (R4 family gate, verified evidence):
#   * Gemma4ForCausalLM APPLIES final_logit_softcapping=30.0 between
#     lm_head and the returned logits (venvs/qwen tf5.17
#     modeling_gemma4.py:1864-1867; config text_config.final_logit_
#     softcapping=30.0) — the chunked path's head math is lm_head∘norm
#     ONLY, so enabling it for gemma4 would compute WRONG teacher targets;
#     _CHUNK_OK_FAMILIES correctly excludes gemma4 (extending = code change
#     + its own review, precompute_teacher_logits.py header).
#   * The Xid-31 CE-pressure class does NOT apply: those faults were
#     gpt-oss's IT_DEVICE_MAP=auto cross-GPU copy-engine traffic; gemma-4
#     shards are single-GPU (no cross-GPU CE), and this exact legacy lane
#     ran fault-free twice (top-64 + tail-added, 09-27). Memory: legacy
#     v1 peaked 79.3/80GB at row maxlen ~1016; task rows max 830 -> lower.
#
# STALE-KEY LANDMINE (why the nogen copy is FILTERED): the existing cache
# holds keys 0-25999 (26k nogen+niah mix). Aug keys 20000-39999 are TASK
# rows — copying the old shards verbatim would collide stale NIAH keys
# 20000-25999 with the rekeyed task keys (train_kd_cached merges all
# shard files into one dict; the len-assert would *probably* catch it, but
# a coincidental length match = silent wrong teacher). Copy keeps keys
# < 20000 only, asserted.
#
# Usage: G4A_GPUS="0 1 2 3 4 5 6 7" bash scripts/g4_aug_phaseA_local.sh
#   (fewer GPUs => shards run in waves, one shard per GPU at a time —
#    NEVER two shards on one GPU: legacy peak is ~79G/80G)
# Status: /tmp/g4_aug_phaseA_status (OK = cache assembled + verified)
cd /datadrive/invisibletext
export IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ \
  HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_DISABLE_XET=1 \
  TOKENIZERS_PARALLELISM=false
PY=${G4A_PY:-venvs/qwen/bin/python}
TASKFILE=data/gemma4_train_general.jsonl
TDIR=data/gemma4_train_general_tlogits
DST=data/gemma4_train_aug_tlogits
ST=/tmp/g4_aug_phaseA_status
read -ra GPUARR <<< "${G4A_GPUS:-0 1 2 3 4 5 6 7}"
NG=${#GPUARR[@]}
rm -f $ST

fail() { echo "$1"; echo "$1" > $ST; exit 1; }

[ "$(wc -l < $TASKFILE)" -eq 20000 ] || fail "G4A_GATE_FAIL task-rows"
[ "$(wc -l < data/gemma4_train_aug.jsonl)" -eq 40000 ] || fail "G4A_GATE_FAIL aug-rows"
[ "$(ls data/gemma4_train_nogen_niah_tlogits/shard_*.npz | wc -l)" -eq 8 ] \
  || fail "G4A_GATE_FAIL source-cache-shards"
$PY -c "import torch,numpy;assert torch.cuda.is_available();import sys;sys.path.insert(0,'scripts');import erasure_gemma4" \
  || fail "G4A_GATE_FAIL env"
FREE=$(df --output=avail -BG /datadrive | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 40 ] || fail "G4A_GATE_FAIL disk ${FREE}G < 40G"

# --- fan-out: 8 shards in waves of $NG, one shard per GPU ---
for ((base=0; base<8; base+=NG)); do
  PIDS=()
  for ((k=0; k<NG && base+k<8; k++)); do
    S=$((base+k)); G=${GPUARR[k]}
    CUDA_VISIBLE_DEVICES=$G nohup $PY scripts/precompute_teacher_logits.py \
      --train-file $TASKFILE --shard $S --num-shards 8 \
      --tail-samples 32 --bs 4 --out-dir $TDIR \
      > logs/g4_aug_tlogits_$S.log 2>&1 &
    PIDS+=($!)
    echo "shard $S -> gpu $G pid ${PIDS[-1]}"
  done
  wait "${PIDS[@]}"
done

OK=1
for S in 0 1 2 3 4 5 6 7; do
  grep -q "veto tripwire ok" logs/g4_aug_tlogits_$S.log || { echo "SHARD $S: NO TRIPWIRE"; OK=0; }
  grep -q "^saved .* -> $TDIR/shard_$S.npz" logs/g4_aug_tlogits_$S.log || { echo "SHARD $S: NO SAVE"; OK=0; }
done
[ $OK -eq 1 ] || fail "G4A_SHARD_FAIL"
echo "all 8 task shards saved + tripwires ok"

# --- assemble aug cache: filtered nogen copy (keys<20000) + rekey +20000 ---
$PY - <<'EOF' || fail "G4A_ASSEMBLE_FAIL"
import json, os, re
import numpy as np
SRC = 'data/gemma4_train_nogen_niah_tlogits'
TSK = 'data/gemma4_train_general_tlogits'
DST = 'data/gemma4_train_aug_tlogits'
os.makedirs(DST, exist_ok=True)
seen = {}
for s in range(8):
    d = np.load(f'{SRC}/shard_{s}.npz')
    out = {}
    for k in d.files:
        m = re.fullmatch(r'([a-z]+)_(\d+)', k)
        assert m, k
        if int(m.group(2)) < 20000:          # drop stale NIAH keys 20000-25999
            out[k] = d[k]
    rows = {int(k.split('_')[1]) for k in out}
    assert len(rows) == 2500, (s, len(rows))  # 20000/8 per shard
    np.savez_compressed(f'{DST}/shard_{s}.npz', **out)
    for r in rows:
        assert seen.setdefault(r, s) == s, f'dup key {r}'
for s in range(8):
    d = np.load(f'{TSK}/shard_{s}.npz')
    out = {}
    for k in d.files:
        m = re.fullmatch(r'([a-z]+)_(\d+)', k)
        assert m, k
        out[f'{m.group(1)}_{int(m.group(2)) + 20000}'] = d[k]
    rows = {int(k.split('_')[1]) for k in out}
    assert min(rows) >= 20000 and max(rows) < 40000, (min(rows), max(rows))
    # V2 (sign-off): top-64-only defect must fail HERE, not at phase-B load
    assert any(k.startswith('ts_') for k in out), f'shard {s}: no ts_ keys'
    np.savez_compressed(f'{DST}/shard_{s + 8}.npz', **out)
    for r in rows:
        assert r not in seen, f'collision {r}'
        seen[r] = s + 8
assert set(seen) == set(range(40000)), (len(seen), min(seen), max(seen))
# per-row length parity vs the aug train file (the trainer's own assert,
# verified here at assembly time for all 40k rows)
rows = [len(json.loads(l)['input_ids'])
        for l in open('data/gemma4_train_aug.jsonl')]
for s in range(16):
    d = np.load(f'{DST}/shard_{s}.npz')
    for k in d.files:
        p, i = k.split('_')
        if p == 'lp':
            assert d[k].shape[0] == rows[int(i)], (k, d[k].shape, rows[int(i)])
        if p == 'ts':
            assert d[k].shape == (rows[int(i)], 32), k
json.dump({f'shard_{s}': ('legacy (filtered copy of '
                          'gemma4_train_nogen_niah_tlogits, keys<20000)'
                          if s < 8 else 'legacy (task rows, rekey +20000)')
           for s in range(16)},
          open(f'{DST}/MODES.json', 'w'), indent=1)
print('ASSEMBLE_OK: 16 shards, keys 0-39999 exactly, tail (ts_) present, '
      'lengths match data/gemma4_train_aug.jsonl, MODES.json written')
EOF
[ "$(ls $DST/shard_*.npz | wc -l)" -eq 16 ] || fail "G4A_ASSEMBLE_FAIL shard-count"
echo OK > $ST
echo "G4_AUG_PHASEA_DONE $(date -u)"
