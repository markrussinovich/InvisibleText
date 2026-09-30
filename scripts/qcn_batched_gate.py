"""BATCHED-VETO GATE — characterization sign-off binding condition 3.

The .9 self-tests certified the qwen3_next veto at bs=1; the probe-mask
lane runs bs=8. This gate certifies the batched veto paths (attention
and-mask + two-pass DeltaNet over a ragged right-padded batch, cache-write
skip at B>1) on 8 REAL rows of the built probe set, batched EXACTLY as
probe_qcn_erase.collect_features_2pos batches them (same holdout filter,
row order, right padding, attention mask, use_cache=False), via the same
certified loader path.

It runs under the PER-TOKEN EXPERT INSTRUMENT (IT_MOE_PER_TOKEN=1 in the
lane; moe_per_token_enable() below is authoritative) so the comparison is
exact: content-patch the inner span ids (delimiters kept, length
preserved) and assert non-span hidden states are torch.equal across ALL
49 states. Per the amended interpretation rule, the numerics excuse is
SPENT under the instrument — ANY non-span diff is a veto leak: the gate
fails, the chain STOPS, and the failure escalates to the orchestrator.
Never fall back to bs=1 silently; never loosen the assert (no epsilon).
The MoE mode only removes the batched-GEMM rounding channel; the veto
geometry being certified is identical in native mode, which the
characterization lanes proper then use.

Tripwires: (a) eraser must find a span in ALL 8 rows (both variants, same
geometry); (b) MoE call counter must equal 2 x n_moe — a silent
fall-through to native execution invalidates the exactness rule and fails
loudly; (c) patched batch re-validated delimiter-exact-once.

    IT_MODEL=<snapshot> IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager \
    IT_MOE_PER_TOKEN=1 CUDA_VISIBLE_DEVICES=0,1,2,3 \
    venvs/g3/bin/python scripts/qcn_batched_gate.py
"""

import argparse
import json

import torch
import transformers.models.qwen3_next.modeling_qwen3_next as q3n

from common import (MODEL_NAME, find_subsequence, get_tokenizer,
                    holdout_filter, load_model, set_seed)
from erasure_qwen3next import (attach, moe_call_count, moe_per_token_enable,
                               moe_reset_call_count)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=MODEL_NAME)
    ap.add_argument("--probe-file", default="data/qcn_probe_general.jsonl")
    ap.add_argument("--rows", type=int, default=8,
                    help="batch size; must match the probe-mask lane bs")
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer()
    # EXACTLY the probe lane's row selection: holdout filter, file order
    rows = holdout_filter([json.loads(l) for l in open(args.probe_file)],
                          kind="probe")[: args.rows]
    assert len(rows) == args.rows, (len(rows), args.rows)

    model = load_model(args.ckpt)
    model.eval()
    model.config.use_cache = False  # probe path parity (cache-less veto)
    assert model.config.model_type == "qwen3_next", model.config.model_type
    eraser = attach(model, tokenizer)
    moe_per_token_enable()  # authoritative; lane env is belt-and-braces
    n_moe = sum(isinstance(l.mlp, q3n.Qwen3NextSparseMoeBlock)
                for l in model.model.layers)
    assert n_moe > 0

    # batch construction EXACTLY as collect_features_2pos
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None
    maxlen = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((len(rows), maxlen), pad_id, dtype=torch.long)
    att = torch.zeros((len(rows), maxlen), dtype=torch.long)
    for j, r in enumerate(rows):
        n = len(r["input_ids"])
        ids[j, :n] = torch.tensor(r["input_ids"])
        att[j, :n] = 1
    ids, att = ids.to(model.device), att.to(model.device)

    # content-patched variant: replace the INNER span ids (delimiters kept,
    # length preserved, so positions/padding are identical between forwards)
    filler = tokenizer(" the", add_special_tokens=False).input_ids
    assert len(filler) == 1, filler
    open_ids, close_ids = eraser.open_ids, eraser.close_ids
    ids2 = ids.clone()
    for j, r in enumerate(rows):
        seq = r["input_ids"]
        o = find_subsequence(seq, open_ids)
        c = find_subsequence(seq, close_ids)
        assert len(o) == 1 and len(c) == 1 and o[0] < c[0], (j, o, c)
        lo, hi = o[0] + len(open_ids), c[0]
        assert hi > lo, "empty inner span"
        ids2[j, lo:hi] = filler[0]
        # tripwire (c): the patch must not create/destroy delimiters
        s = ids2[j].tolist()
        assert len(find_subsequence(s, open_ids)) == 1
        assert len(find_subsequence(s, close_ids)) == 1
    assert not torch.equal(ids, ids2), "patch changed nothing"

    print(f"gate: {len(rows)} rows, lens "
          f"{[len(r['input_ids']) for r in rows]}, padded to {maxlen}; "
          f"per-token MoE instrument ON, n_moe={n_moe}", flush=True)
    moe_reset_call_count()
    with torch.no_grad():
        out1 = model(input_ids=ids, attention_mask=att,
                     output_hidden_states=True)
        span1 = eraser.span_map.clone()
        out2 = model(input_ids=ids2, attention_mask=att,
                     output_hidden_states=True)
        span2 = eraser.span_map.clone()
    # tripwire (a): span found in every row, identical geometry both passes
    assert bool(span1.any(dim=1).all()), "eraser found no span in some row"
    assert torch.equal(span1, span2), "span geometry differs under patch"
    # tripwire (b): per-token forwards actually executed — 2 x n_moe
    assert moe_call_count() == 2 * n_moe, (moe_call_count(), 2 * n_moe)

    outside = (~span1) & att.bool()  # non-span, non-pad positions
    bad = []
    for l, (h1, h2) in enumerate(zip(out1.hidden_states, out2.hidden_states)):
        m = outside.to(h1.device)
        if not torch.equal(h1[m], h2[m]):
            bad.append(l)
    assert not bad, (
        f"VETO LEAK: non-span hidden states differ at layers {bad} under "
        "bs=8 span-content patch with the per-token instrument active — "
        "STOP the chain and escalate; do not fall back to bs=1, do not "
        "loosen this assert")
    print(f"  {len(out1.hidden_states)} hidden states x "
          f"{int(outside.sum())} non-span positions bit-identical; "
          f"span tokens/row {span1.sum(1).tolist()}; "
          f"MoE per-token forwards {moe_call_count()}")
    print("BATCHED_GATE_OK")
