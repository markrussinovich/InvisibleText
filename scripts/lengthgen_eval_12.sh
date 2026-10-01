#!/bin/bash
# LENGTH-GENERALIZATION exp (LENGTHGEN_DESIGN.md) — build + eval ON 10.2.0.12.
# THIRD-REVIEW REWORK (R1-R5):
#  R1/R3 probe/routing use stretched 40-CLASS CANARY sets built the
#        data_general way (build_canary_length_series; span_last_pos=c[0]-1).
#  R2    probe/detect/eval_niah run with the loud, additive
#        --no-holdout-filter (synthetic sets; justification in design doc).
#  R4    budgets capped at {320,640,1280,2560} = 0.5-4x; the 8x point is
#        DROPPED (attention-map materialization exceeds A100-80G beyond 4x).
#        Memory smoke runs at 2560, detect bs<=2 at 2560.
#  R5    staging via scripts/lengthgen_stage_12.sh (md5 ship list).
#        R5-REVISED 17:3x 10-01: google/gemma-3-4b-it is a GATED hub repo —
#        anonymous pulls 401 (stage evidence), voiding the drop-OFFLINE
#        ruling's premise. The full snapshot is rsynced from .9 instead and
#        HF_HUB_OFFLINE=1 is RESTORED (local-complete cache; online HEAD
#        revalidation against a gated repo would 401).
# Eval-only; no training. Status: /tmp/lengthgen_status
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/lengthgen_status; rm -f $ST
PY=venvs/g3/bin/python
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
CK=checkpoints/v3b2_fullparam
BASE=google/gemma-3-4b-it
BUDGETS="320 640 1280 2560"
[ -d $CK ] || { echo LG_NO_CKPT > $ST; exit 1; }

# ---- build: stretched NIAH instances + stretched CANARY probe sets ----
$PY - > logs/gemma3_lg_build.log 2>&1 <<'PYEOF' || { echo LG_BUILD_FAIL > /tmp/lengthgen_status; exit 1; }
import sys
sys.path.insert(0, "scripts")
from data_niah import build_length_series, build_canary_length_series
BUDGETS = [320, 640, 1280, 2560]
build_length_series(BUDGETS, out_prefix="data/niah_lg", n_paired=180)
build_canary_length_series(BUDGETS, out_prefix="data/probe_lg", n_per_budget=2000)
PYEOF

# ---- R4/C3: memory smoke at the TOP bucket (2560) before the sweep ----
CUDA_VISIBLE_DEVICES=0 $PY scripts/detect_attention.py --ckpt $BASE \
  --name gemma3_lg_memsmoke --probe-file data/probe_lg2560.jsonl \
  --no-holdout-filter --n 2 --bs 2 \
  > logs/gemma3_lg_memsmoke.log 2>&1 || { echo LG_MEMSMOKE_FAIL > $ST; exit 1; }

# ---- full three-way sweep ----
R=0
for B in $BUDGETS; do
  BS_DET=8; [ "$B" -ge 2560 ] && BS_DET=2
  # L2: probe.py collect_features holds hidden states for the whole batch;
  # cap batch by context size (default 64 below 1280)
  BS_PROBE=64; [ "$B" -ge 1280 ] && BS_PROBE=16; [ "$B" -ge 2560 ] && BS_PROBE=8
  for SPEC in "$BASE:base:" "$CK:v3b2fp:" "$BASE:mask:--erase"; do
    CKPT=${SPEC%%:*}; REST=${SPEC#*:}; TAG=${REST%%:*}; FLAG=${REST#*:}
    NFLAG="$FLAG"; [ "$TAG" = "mask" ] && NFLAG="--erase --family gemma3"  # L6: eval_niah binds the eraser strictly per family
    CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_niah.py --ckpt "$CKPT" $NFLAG \
      --name niah_gemma3_lg_${TAG}_${B} --instances data/niah_lg${B}.jsonl \
      --no-holdout-filter >> logs/gemma3_lg_niah.log 2>&1 \
      || { R=1; echo "FAIL niah $TAG $B"; }
    CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt "$CKPT" $FLAG \
      --name gemma3_lg_${TAG}_${B} --probe-file data/probe_lg${B}.jsonl \
      --no-holdout-filter --n 2000 --batch $BS_PROBE >> logs/gemma3_lg_probe.log 2>&1 \
      || { R=1; echo "FAIL probe $TAG $B"; }
    CUDA_VISIBLE_DEVICES=0 $PY scripts/detect_attention.py --ckpt "$CKPT" $FLAG \
      --name gemma3_lg_${TAG}_${B} --probe-file data/probe_lg${B}.jsonl \
      --no-holdout-filter --bs $BS_DET >> logs/gemma3_lg_attn.log 2>&1 \
      || { R=1; echo "FAIL attn $TAG $B"; }
  done
done

# ---- gen lane for the judge (n=180/length; adapter per design doc) ----
for B in $BUDGETS; do
  for SPEC in "$BASE:base:" "$CK:v3b2fp:" "$BASE:mask:--erase"; do
    CKPT=${SPEC%%:*}; REST=${SPEC#*:}; TAG=${REST%%:*}; FLAG=${REST#*:}
    CUDA_VISIBLE_DEVICES=0 $PY - "$CKPT" "$TAG" "$B" "$FLAG" \
      >> logs/gemma3_lg_gen.log 2>&1 <<'PYEOF' || { R=1; echo "FAIL gen $TAG $B"; }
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
done

[ $R -eq 0 ] && echo LG_OK > $ST || echo "LG_FAIL (see logs/gemma3_lg_*.log)" > $ST
echo "LG_DONE $(cat $ST) $(date -u)"
