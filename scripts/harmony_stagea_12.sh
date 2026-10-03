#!/bin/bash
# Stage-A cache, TASK segment (16,125 rows) — harmony repair, .12.
# Endorsed by stage-A sign-off: mini self-test gate -> 4 sequential shards
# (r27 legacy convention: bs2, tail 32) + ctrl-tokens -> spot-check gate.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/harmony_stagea_status; rm -f $ST
trap '[ -s "$ST" ] || echo "STAGEA_FAIL_trap rc=$?" > "$ST"' EXIT
export CUDA_VISIBLE_DEVICES=0,1,2,3 IT_MODEL=checkpoints/gptoss120b_base_bf16 \
  IT_TAG=gptoss_ IT_DEVICE_MAP=auto TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python3 scripts/erasure_gptoss.py --ckpt checkpoints/gptoss120b_base_bf16 \
  --probe-file data/gptoss_probe_general.jsonl --n 2 --dense-moe \
  > logs/harmony_stagea_minitest.log 2>&1
grep -q "all self-tests passed" logs/harmony_stagea_minitest.log && \
grep -q "masked 0/2, plain 2/2" logs/harmony_stagea_minitest.log || \
  { echo STAGEA_FAIL_minitest > $ST; exit 1; }
T0=$(date +%s)
for s in 0 1 2 3; do
  python3 scripts/precompute_teacher_logits.py \
    --train-file data/gptoss_train_task_harmony.jsonl --shard $s --num-shards 4 \
    --bs 2 --tail-samples 32 --ctrl-tokens --out-dir data/gptoss_tlogits_harmony_task \
    > logs/harmony_stagea_shard$s.log 2>&1 || { echo STAGEA_FAIL_shard$s > $ST; exit 1; }
  if [ $s -eq 0 ]; then
    D=$(( $(date +%s) - T0 ))
    [ $((4*D)) -lt 50400 ] || { echo STAGEA_FAIL_runtime_projection_${D}s > $ST; exit 1; }
  fi
done
python3 - <<'PY' || { echo STAGEA_FAIL_spotcheck > /tmp/harmony_stagea_status; exit 1; }
import glob, json, math, random
import numpy as np
random.seed(0)
ok = tot = 0
for f in sorted(glob.glob("data/gptoss_tlogits_harmony_task/shard_*.npz")):
    z = np.load(f)
    keys = [k for k in z.files if k.startswith("id_")]
    for k in random.sample(keys, min(5, len(keys))):
        i = k.split("_")[1]
        ids, lp = z[k], z[f"lp_{i}"]
        assert ids.shape[1] == 69, f"K={ids.shape[1]} != 69"
        m = ids[-1] == 200002
        tot += 1
        if m.any() and float(lp[-1][m].max()) > math.log(0.5): ok += 1
print(f"spot-check: {ok}/{tot} final positions carry confident <|return|>")
assert ok >= 0.9 * tot
json.dump({"segment": "task", "teacher": "dense-veto", "ctrl_tokens": True,
           "rows": 16125, "num_shards": 4, "bs": 2, "tail_samples": 32},
          open("data/gptoss_tlogits_harmony_task/MANIFEST.json", "w"), indent=1)
PY
echo STAGEA_OK > $ST
