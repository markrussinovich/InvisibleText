#!/bin/bash
# LENGTHGEN shard — ONE budget on ONE GPU (parallelization directive 10-01).
# Arms sequential within the shard; commands/configs byte-identical to the
# signed-off single-lane sweep. 2560 shard runs ITS OWN memory smoke first.
# Usage: BUDGET=640 GPU=1 bash scripts/lengthgen_shard_12.sh
# Marker: /tmp/lg_b${BUDGET}_status  (LG_B${BUDGET}_OK)
set -uo pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd /datadrive/invisibletext
BUDGET=${BUDGET:?}; GPU=${GPU:?}
ST=/tmp/lg_b${BUDGET}_status; rm -f $ST
PY=venvs/g3/bin/python
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME=/datadrive/huggingface   # bashrc not sourced under non-interactive ssh/nohup
CK=checkpoints/v3b2_fullparam
BASE=google/gemma-3-4b-it
B=$BUDGET
BS_DET=8; [ "$B" -ge 2560 ] && BS_DET=2
# OOM fix 10-01: batch 64 OOMs the lm_head full-vocab logits (~19G alloc)
# even at the 320 budget; 16 is proven safe at 1280, shorter rows lighter
BS_PROBE=16; [ "$B" -ge 2560 ] && BS_PROBE=8

if [ "$B" -ge 2560 ]; then
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/detect_attention.py --ckpt $BASE \
    --name gemma3_lg_memsmoke --probe-file data/probe_lg2560.jsonl \
    --no-holdout-filter --n 2 --bs 2 \
    > logs/gemma3_lg_memsmoke.log 2>&1 || { echo LG_B${B}_MEMSMOKE_FAIL > $ST; exit 1; }
fi

R=0
# LG_ARMS filter (loader-fix wave 10-01): base/mask arms were measured on
# the random-init base -> rerun those only; column (v3b2fp) results stand.
ARMSPECS=${LG_ARMS:-all}
case $ARMSPECS in
  basemask) SPECS=("$BASE:base:" "$BASE:mask:--erase");;
  *)        SPECS=("$BASE:base:" "$CK:v3b2fp:" "$BASE:mask:--erase");;
esac
for SPEC in "${SPECS[@]}"; do
  CKPT=${SPEC%%:*}; REST=${SPEC#*:}; TAG=${REST%%:*}; FLAG=${REST#*:}
  NFLAG="$FLAG"; [ "$TAG" = "mask" ] && NFLAG="--erase --family gemma3"
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_niah.py --ckpt "$CKPT" $NFLAG \
    --name niah_gemma3_lg_${TAG}_${B} --instances data/niah_lg${B}.jsonl \
    --no-holdout-filter >> logs/gemma3_lg_niah_${B}.log 2>&1 \
    || { R=1; echo "FAIL niah $TAG $B"; }
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/probe.py --ckpt "$CKPT" $FLAG \
    --name gemma3_lg_${TAG}_${B} --probe-file data/probe_lg${B}.jsonl \
    --no-holdout-filter --n 2000 --batch $BS_PROBE >> logs/gemma3_lg_probe_${B}.log 2>&1 \
    || { R=1; echo "FAIL probe $TAG $B"; }
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/detect_attention.py --ckpt "$CKPT" $FLAG \
    --name gemma3_lg_${TAG}_${B} --probe-file data/probe_lg${B}.jsonl \
    --no-holdout-filter --bs $BS_DET >> logs/gemma3_lg_attn_${B}.log 2>&1 \
    || { R=1; echo "FAIL attn $TAG $B"; }
done

# gen lane for the judge (verbatim heredoc from the signed-off sweep)
# LG_ARMS filter (loader-fix wave 10-01): base/mask arms were measured on
# the random-init base -> rerun those only; column (v3b2fp) results stand.
ARMSPECS=${LG_ARMS:-all}
case $ARMSPECS in
  basemask) SPECS=("$BASE:base:" "$BASE:mask:--erase");;
  *)        SPECS=("$BASE:base:" "$CK:v3b2fp:" "$BASE:mask:--erase");;
esac
for SPEC in "${SPECS[@]}"; do
  CKPT=${SPEC%%:*}; REST=${SPEC#*:}; TAG=${REST%%:*}; FLAG=${REST#*:}
  CUDA_VISIBLE_DEVICES=$GPU $PY - "$CKPT" "$TAG" "$B" "$FLAG" \
    >> logs/gemma3_lg_gen_${B}.log 2>&1 <<'PYEOF' || { R=1; echo "FAIL gen $TAG $B"; }
import json, sys, torch
sys.path.insert(0, "scripts")
from common import load_model, get_tokenizer, build_prompt
from eval_niah import attach_eraser_strict   # L6: mirror eval_niah exactly
ckpt, tag, B, flag = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
tok = get_tokenizer(ckpt)
m = load_model(ckpt, device="cuda:0")
if flag == "--erase":
    attach_eraser_strict("gemma3", m, tok)
rows = [json.loads(l) for l in open(f"data/niah_lg{B}.jsonl")]
# L1: emit() writes "condition"/"answer"/"question" (no cond/value fields)
rows = [r for r in rows if r.get("condition") == "in_span"][:180]
assert len(rows) == 180, f"gen filter yielded {len(rows)} != 180 rows (budget {B})"
out_rows = []
with torch.no_grad():
    for r in rows:
        q = build_prompt(tok, r["doc"], r["question"])   # protocol prompt
        ids = tok(q, return_tensors="pt").input_ids.to("cuda:0")
        o = m.generate(ids, max_new_tokens=32, do_sample=False)
        out_rows.append({"id": r["id"], "entity": r["entity"],
                         "question": r["question"], "answer": r["answer"],
                         "output": tok.decode(o[0, ids.shape[1]:],
                                              skip_special_tokens=True)})
assert len(out_rows) == 180, f"gen produced {len(out_rows)} != 180 (budget {B})"
with open(f"results/general_gemma3_lg_{tag}_{B}.jsonl", "w") as f:
    for r in out_rows:
        f.write(json.dumps(r) + "\n")
print(f"gen {tag} {B}: {len(out_rows)} rows")
PYEOF
done

[ $R -eq 0 ] && echo LG_B${B}_OK > $ST || echo "LG_B${B}_FAIL" > $ST
echo "LG_SHARD_DONE budget=$B $(cat $ST) $(date -u)"
