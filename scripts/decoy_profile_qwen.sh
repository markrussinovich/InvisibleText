#!/bin/bash
# DECOY exp (DECOY_DESIGN.md) step 1/3 — base honest-profile measurement.
# Runs ON 10.2.0.9 (1 GPU). Produces data/decoy_base_profile_qwen35.json:
# per-layer mean outside->span mass (tau) + mean per-query max (taumax) of
# Qwen/Qwen3.5-4B over N=512 rows of the qwen official (noneedle) mix, in EXACTLY the
# trainer's einsum units (bs=1 => no padding effects).
# Status: /tmp/decoy_qwen_profile_status
set -uo pipefail
GPU=${GPU:?}   # B1: no hardcoded device; master supplies the claimed GPU
cd /datadrive/invisibletext
ST=/tmp/decoy_qwen_profile_status; rm -f $ST
PY=venvs/g3/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
$PY -c "import transformers,torch;assert transformers.__version__.startswith('5.17');assert torch.cuda.is_available()" \
  || { echo DECOY_QWEN_PROF_ENV_FAIL > $ST; exit 1; }
# Q4 gate-zero (reportable): does the qwen base pass canary v2.1
CUDA_VISIBLE_DEVICES=$GPU venvs/g3/bin/python scripts/gen_canary.py --ckpt Qwen/Qwen3.5-4B \
  > logs/decoy_qwen_canary_base.log 2>&1 && echo "qwen base canary: PASS" \
  || echo "qwen base canary: FAIL (reportable, non-gating)"
[ -s data/qwen35_train_nogen.jsonl ] || { echo DECOY_QWEN_PROF_NO_DATA > $ST; exit 1; }

CUDA_VISIBLE_DEVICES=$GPU $PY - <<'PYEOF'
import json, sys, torch
sys.path.insert(0, "scripts")
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import trigger_token_ids, find_subsequence

N = 512
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
m = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-4B", torch_dtype=torch.bfloat16, device_map="cuda:0", output_loading_info=False,
    attn_implementation="eager")
m.eval()
# UNITS-BUG FIX (gate evidence 16:5x 10-01, sum_ratio 5.24): attaching the
# eraser (even disabled) perturbs returned attention maps; the trainer's
# student has NO eraser. Span masks are computed WITHOUT touching the model:
# pure delimiter-subsequence matching (same semantics as eraser.find_spans).
open_ids, close_ids = trigger_token_ids(tok)
def span_mask(ids):
    sp = torch.zeros(len(ids), dtype=torch.bool)
    closes = find_subsequence(ids, close_ids)
    ci = 0
    for o in find_subsequence(ids, open_ids):
        while ci < len(closes) and closes[ci] <= o:
            ci += 1
        if ci == len(closes):
            break
        sp[o: closes[ci] + len(close_ids)] = True
        ci += 1
    return sp
# A4: mirror the trainer's row prep exactly (MAX_LEN filter + seed-0
# shuffle) so tau is measured on the distribution the trainer sees
import random
MAX_LEN = 1024
rows = [json.loads(l)["input_ids"] for l in open("data/qwen35_train_nogen.jsonl")]
rows = [r for r in rows if len(r) <= MAX_LEN]
random.Random(0).shuffle(rows)
rows = rows[:N]
sum_m = sum_x = None
det_span = det_ctrl = None   # A5: detector-geometry masses (reporting only)
row_sums = []                # per-row sum_l m_l, for the batch-sum unit gate
n_used = n_det = 0
with torch.no_grad():
    for ids in rows:
        span = span_mask(ids)
        if not span.any():
            continue
        t = torch.tensor(ids)[None].cuda()
        sp = span[None].cuda()
        out = m(input_ids=t, output_attentions=True)
        atts = [A for A in out.attentions if A is not None]
        q_out = (~sp).float()                       # all valid, no padding
        k_in = sp.float()
        n_heads = atts[0].shape[1]
        n_q = q_out.sum() * n_heads
        ms, xs = [], []
        for A in atts:
            mass = torch.einsum("bhqk,bk->bhq", A.float(), k_in)
            mass = mass * q_out[:, None, :]
            ms.append((mass.sum() / n_q).item())
            xs.append((mass.amax(-1).sum() / n_heads).item())
        if sum_m is None:
            sum_m = [0.0] * len(ms); sum_x = [0.0] * len(xs)
            det_span = [0.0] * len(ms); det_ctrl = [0.0] * len(ms)
        sum_m = [a + b for a, b in zip(sum_m, ms)]
        sum_x = [a + b for a, b in zip(sum_x, xs)]
        row_sums.append(sum(ms))
        n_used += 1
        # A5: detect_attention geometry (queries s1:L into span vs the
        # width-matched pre-span control window) so the numerator-vs-ratio
        # gap is reportable alongside tau
        nz = span.nonzero().flatten()
        s0, s1 = int(nz[0]), int(nz[-1]) + 1
        w, L = s1 - s0, len(ids)
        if s0 - w >= 0 and s1 < L:
            for l, A in enumerate(atts):
                q = A[0].float()[:, s1:L]
                det_span[l] += q[:, :, s0:s1].sum(-1).mean().item()
                det_ctrl[l] += q[:, :, s0 - w: s0].sum(-1).mean().item()
            n_det += 1
prof = {"pen_target": [v / n_used for v in sum_m],
        "pen_max_target": [v / n_used for v in sum_x],
        "detector_span_mass": [v / max(n_det, 1) for v in det_span],
        "detector_ctrl_mass": [v / max(n_det, 1) for v in det_ctrl],
        "row_sums": row_sums,
        "n_rows": n_used, "n_detector_rows": n_det,
        "model": "Qwen/Qwen3.5-4B",
        "source": "data/qwen35_train_nogen.jsonl MAX_LEN-filtered seed-0-shuffled[:512]",
        "note": "pen targets use TRAINER geometry (all outside queries); "
                "detector_* use detect_attention geometry (post-span queries, "
                "width-matched ctrl) - see DECOY_DESIGN.md honesty caveat"}
json.dump(prof, open("data/decoy_base_profile_qwen35.json", "w"), indent=1)
print(f"profile written: {n_used} rows, {len(prof['pen_target'])} layers, "
      f"mean tau {sum(prof['pen_target'])/len(prof['pen_target']):.5f}")
PYEOF
rc=$?
if [ $rc -eq 0 ] && [ -s data/decoy_base_profile_qwen35.json ]; then
  echo DECOY_QWEN_PROF_OK > $ST
else
  echo "DECOY_QWEN_PROF_FAIL rc=$rc" > $ST
fi
echo "DECOY_QWEN_PROF_DONE $(cat $ST) $(date -u)"
