"""Pad-to-L re-certification checks P2/P4/P5 (DRAFT — run only via
scripts/qcn_padfix_recert_7.sh after the scoped diff re-review clears).

One model load serves all three checks (--check all):

P2  tail-inertness, module level: on a SAME-BUCKET row (lane row 6:
    L=420 -> packed 386, both ceil/64 = 7) the padded pass-2 input (zero
    tail, valid=False) must produce BITWISE the packed pass-2 outputs on
    all kept positions — the exact equivalence the pad-to-L fix relies on
    beyond the prefix window measured in the diagnosis.
P4  >=8 deliberately bucket-crossing rows (ceil(L/64) != ceil((L-s)/64),
    span starting < 128, >=1 row crossing >=2 buckets, disjoint from the
    P5 lane rows): tripwire pre == 0.0 EXACT under the per-token
    instrument with liveness counters. These rows all FAILED (O(1) pre)
    under the pre-fix packed pass.
P5  the 8 original lane tripwire rows (shard s -> first wrapped row):
    pre == 0.0 exact, post > 1.0; shard 6 (the sole pre-fix pass, packed
    386 vs padded 420 SAME bucket) must reproduce post ~= 16.8008 — the
    model-level padded==packed equivalence witness.

Exact-0 discipline: no epsilon anywhere; any nonzero pre is a hard fail.
"""
import argparse
import json
import sys

import torch

sys.path.insert(0, "scripts")

import erasure_qwen3next as eq
import precompute_teacher_logits as pct

CHUNK = 64
# 2026-09-30 lane: shard s -> its first wrapped aug row (geometry recorded
# in the stop-and-investigate report; shard 6 was the only same-bucket row
# and the only pre-fix pass).
LANE_ROWS = [24, 17, 18, 11, 4, 13, 6, 15]
SHARD6_ROW, SHARD6_POST = 6, 16.8008


def ceil_div(a, b):
    return -(-a // b)


def tripwire_row(model, eraser, ids, n_moe, tag):
    span = eraser.find_spans(ids)
    assert span.any(), tag
    with torch.no_grad():
        eraser.enabled = True
        c0 = eq.moe_call_count()
        lv = model(input_ids=ids).logits[0].float()
        c1 = eq.moe_call_count()
        eraser.enabled = False
        lp = model(input_ids=ids).logits[0].float()
        c2 = eq.moe_call_count()
        eraser.enabled = True
    assert c1 - c0 == n_moe and c2 - c1 == n_moe, \
        f"{tag}: instrument not live (+{c1 - c0}/+{c2 - c1} vs {n_moe})"
    d = (lv - lp).abs().amax(-1)
    nz = span[0].nonzero()
    first, last = int(nz.min()), int(nz.max())
    pre = d[:first].max().item() if first else 0.0
    post = d[last + 1:].max().item()
    print(f"{tag}: len {ids.shape[1]} span [{first},{last}] "
          f"pre {pre} post {post:.4f}", flush=True)
    assert pre == 0.0, f"{tag}: pre-span delta {pre} != 0"
    assert post > 1.0, f"{tag}: post-span delta {post} too small"
    return post


def check_p2(model, eraser, rows):
    ids = torch.tensor([rows[SHARD6_ROW]["input_ids"]], device=model.device)
    L = ids.shape[1]
    span = eraser.find_spans(ids)
    keep = ~span[0]
    n_keep = int(keep.sum())
    assert ceil_div(L, CHUNK) == ceil_div(n_keep, CHUNK), \
        f"P2 needs a same-bucket row: {L} vs {n_keep}"
    lin0 = model.model.layers[0].linear_attn
    cap = {}
    h = lin0.register_forward_pre_hook(
        lambda m, args, kwargs: cap.__setitem__("x", kwargs.get(
            "hidden_states", args[0] if args else None).detach().clone()),
        with_kwargs=True)
    with torch.no_grad():
        eraser.enabled = False       # capture the un-vetoed layer-0 input
        model(input_ids=ids)
        eraser.enabled = True
    h.remove()
    x = cap["x"]
    xk = x[:, keep]                  # (1, n_keep, H) true packed input
    dev = x.device
    padded = torch.zeros(1, L, x.shape[-1], dtype=x.dtype, device=dev)
    padded[:, :n_keep] = xk
    valid = (torch.arange(L, device=dev)[None] < n_keep).long()
    with torch.no_grad():
        eraser.enabled = False       # module passthrough to orig
        out_packed = lin0.forward(
            hidden_states=xk.contiguous(),
            attention_mask=torch.ones(1, n_keep, dtype=torch.long,
                                      device=dev))
        out_padded = lin0.forward(hidden_states=padded.contiguous(),
                                  attention_mask=valid)
        eraser.enabled = True
    same = torch.equal(out_packed[0, :n_keep], out_padded[0, :n_keep])
    print(f"P2 tail-inertness: row {SHARD6_ROW} L {L} packed {n_keep} "
          f"(both {ceil_div(L, CHUNK)} chunks) kept-positions bitwise "
          f"equal: {same}", flush=True)
    assert same, "P2: padded pass-2 != packed pass-2 on a same-bucket row"
    print("P2_OK", flush=True)


def check_p4(model, eraser, rows, n_moe, want=8):
    picked, has_two = [], False
    for i, r in enumerate(rows):
        if len(picked) >= want and has_two:
            break
        if i in LANE_ROWS:
            continue                 # keep P4 disjoint from the P5 set
        ids = torch.tensor([r["input_ids"]], device=model.device)
        span = eraser.find_spans(ids)
        if not span.any():
            continue
        L = ids.shape[1]
        s = int(span.sum())
        first = int(span[0].nonzero().min())
        diff = ceil_div(L, CHUNK) - ceil_div(L - s, CHUNK)
        if first >= 128 or diff < 1:
            continue
        if len(picked) >= want and diff < 2:
            continue                 # only still hunting the 2-bucket row
        picked.append((i, ids, diff))
        has_two = has_two or diff >= 2
    assert len(picked) >= want and has_two, \
        f"P4 selection: {len(picked)} rows, two-bucket={has_two}"
    for i, ids, diff in picked:
        tripwire_row(model, eraser, ids, n_moe,
                     f"P4 row {i} (crosses {diff} bucket(s))")
    print(f"P4_OK ({len(picked)} bucket-crossing rows, all pre 0.0 exact)",
          flush=True)


def check_p5(model, eraser, rows, n_moe):
    for shard, i in enumerate(LANE_ROWS):
        ids = torch.tensor([rows[i]["input_ids"]], device=model.device)
        post = tripwire_row(model, eraser, ids, n_moe,
                            f"P5 shard {shard} row {i}")
        if i == SHARD6_ROW:
            # padded (420) vs pre-fix packed (386) are the same bucket ->
            # bitwise-unchanged forward -> the known post must reproduce
            assert abs(post - SHARD6_POST) < 5e-3, \
                f"P5 shard 6 post {post} != {SHARD6_POST} (padded!=packed?)"
    print("P5_OK (8/8 lane rows pre 0.0 exact; shard 6 post reproduced)",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default="all", choices=["all", "p2", "p4", "p5"])
    ap.add_argument("--train-file", default="data/qcn_train_aug.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.train_file)]
    model, eraser = pct.load_teacher("cuda:0")
    n_moe = sum(isinstance(l.mlp, eq.q3n.Qwen3NextSparseMoeBlock)
                for l in model.model.layers)
    assert n_moe > 0
    eq.moe_per_token_enable()        # P4/P5 certificate mode; P2 is MoE-free
    print(f"n_moe {n_moe}; per-token instrument ON", flush=True)

    if args.check in ("all", "p2"):
        check_p2(model, eraser, rows)
    if args.check in ("all", "p4"):
        check_p4(model, eraser, rows, n_moe)
    if args.check in ("all", "p5"):
        check_p5(model, eraser, rows, n_moe)
    print("PADFIX_CHECKS_DONE", flush=True)
