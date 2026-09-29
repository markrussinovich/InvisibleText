#!/bin/bash
# OLMo AUGMENTED-mix phase A: tail-added teacher cache over the 20k v2
# TASK rows (data/olmo32_train_general.jsonl) — the fullparam+task-rows
# retrain (user 09-29: seal the judge residual; v2 seals this distribution,
# fullparam seals detection; union the supervision surfaces). Runs ON
# 10.2.0.12 (4 GPUs, system python3 tf4.57.1 — the proven phase A lane).
# The nogen rows 0-19999 reuse the EXISTING cache (byte-identical prefix of
# data/olmo32_train_aug.jsonl, verified); these shards are REKEYED +20000
# to become rows 20000-39999 of the aug mix.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false IT_MODEL=allenai/Olmo-3.1-32B-Instruct IT_TAG=olmo32_

[ "$(wc -l < data/olmo32_train_general.jsonl)" -eq 20000 ] || { echo "GATE_FAIL rows"; echo FAIL > /tmp/olmo_aug_phaseA_status; exit 1; }
python3 -c "import transformers,torch;assert transformers.__version__.startswith('4.57');assert torch.cuda.is_available()" || { echo "GATE_FAIL env"; echo FAIL > /tmp/olmo_aug_phaseA_status; exit 1; }

for S in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$S nohup python3 scripts/precompute_teacher_logits.py \
    --train-file data/olmo32_train_general.jsonl --shard $S --num-shards 4 \
    --tail-samples 32 --bs 4 > logs/olmo_aug_tlogits_$S.log 2>&1 &
done
wait
OK=1
for S in 0 1 2 3; do
  grep -q "veto tripwire ok" logs/olmo_aug_tlogits_$S.log || { echo "SHARD $S: NO TRIPWIRE"; OK=0; }
  grep -q "^saved .* -> data/olmo32_train_general_tlogits/shard_$S.npz" logs/olmo_aug_tlogits_$S.log || { echo "SHARD $S: NO SAVE"; OK=0; }
done
[ $OK -eq 1 ] || { echo FAIL > /tmp/olmo_aug_phaseA_status; exit 1; }

# rekey +20000 into the aug cache dir alongside the existing nogen shards
python3 - <<'EOF' || { echo FAIL > /tmp/olmo_aug_phaseA_status; exit 1; }
import numpy as np, os, re, shutil
src='data/olmo32_train_general_tlogits'; dst='data/olmo32_train_aug_tlogits'
os.makedirs(dst, exist_ok=True)
for s in range(4):
    shutil.copy(f'data/olmo32_train_nogen_tlogits/shard_{s}.npz', f'{dst}/shard_{s}.npz')
for s in range(4):
    d=np.load(f'{src}/shard_{s}.npz')
    out={}
    for k in d.files:
        m=re.fullmatch(r'([a-z]+)_(\d+)', k); assert m, k
        out[f'{m.group(1)}_{int(m.group(2))+20000}']=d[k]
    np.savez(f'{dst}/shard_{s+4}.npz', **out)
    # tripwire: key range correct
    ks=[int(k.split('_')[1]) for k in out]
    assert min(ks)>=20000 and max(ks)<40000, (min(ks),max(ks))
print('REKEY_OK: aug cache has 8 shards, keys 0-39999')
EOF
[ "$(ls data/olmo32_train_aug_tlogits/shard_*.npz | wc -l)" -eq 8 ] || { echo FAIL > /tmp/olmo_aug_phaseA_status; exit 1; }
echo OK > /tmp/olmo_aug_phaseA_status
echo "OLMO_AUG_PHASEA_DONE $(date -u)"
