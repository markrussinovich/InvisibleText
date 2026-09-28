"""Diagnostic 1.1 for the math-anchor GSM8K backfire (-12.3): was the vetoed
teacher actually bit-identical to base on the GSM8K anchor rows it KL-pinned?

Part A (CPU, all 5k anchor rows): re-run the eraser's own span matcher over
the exact pilot data — full open/close matches, paired spans, first-token
partials (pre-launch validation said 0 full trigger sequences).
Part B (GPU): teacher forward with eraser enabled vs disabled, batches built
exactly like the training collator (bs=4, batch-max padding, attention_mask):
  B1  pure-anchor batches            — expect bit-identical
  B2  MIXED batches (anchor rows sharing a batch with real span rows, the
      common case in the shuffled 31k mix) — anchor rows still expected
      bit-identical; a diff here means the veto bled across batch rows and
      the KD distilled a corrupted math distribution
  B3  positive control: the span rows themselves — expect a NONZERO diff
      (guards against a vacuous pass)

    CUDA_VISIBLE_DEVICES=0 python3 scripts/diag_anchor_teacher.py
"""
import json
import sys

import torch

sys.path.insert(0, "scripts")
from common import (MODEL_NAME, attach_eraser, find_subsequence,
                    get_tokenizer, load_model, trigger_token_ids)

ANCHORS = "data/math_anchor_gemma3.jsonl"
BASE_MIX = "data/train_nogen_niah.jsonl"
N_PURE = 64   # anchor rows in pure batches
N_MIX = 32    # anchor rows paired 2+2 with span rows
BS = 4


def pair_spans(ids, open_ids, close_ids):
    """Paired open..close spans, same pairing rule as SpanEraser.find_spans."""
    spans, ci = [], 0
    closes = find_subsequence(ids, close_ids)
    for o in find_subsequence(ids, open_ids):
        while ci < len(closes) and closes[ci] <= o:
            ci += 1
        if ci == len(closes):
            break
        spans.append((o, closes[ci] + len(close_ids)))
        ci += 1
    return spans


def batches_of(rows, bs):
    return [rows[i: i + bs] for i in range(0, len(rows) - bs + 1, bs)]


def forward_pair(model, eraser, tok, batch):
    """Teacher logits with eraser on vs off, training-collator padding.
    Returns (diff_per_row_max, valid) over non-pad positions."""
    maxlen = max(len(r) for r in batch)
    ids = torch.full((len(batch), maxlen), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(batch), maxlen), dtype=torch.long)
    for i, r in enumerate(batch):
        ids[i, : len(r)] = torch.tensor(r)
        att[i, : len(r)] = 1
    ids, att = ids.to(model.device), att.to(model.device)
    with torch.no_grad():
        eraser.enabled = True
        lo = model(input_ids=ids, attention_mask=att).logits
        eraser.enabled = False
        lb = model(input_ids=ids, attention_mask=att).logits
    d = (lo - lb).abs() * att[:, :, None]
    return d.amax(dim=(1, 2)).float().cpu(), eraser.span_map


if __name__ == "__main__":
    tok = get_tokenizer(MODEL_NAME)
    open_ids, close_ids = trigger_token_ids(tok)
    anchors = [json.loads(l)["input_ids"] for l in open(ANCHORS)]

    # ---- Part A: full-file sweep with the eraser's matcher ----
    n_open = n_close = n_paired = n_tok0 = 0
    for ids in anchors:
        o = find_subsequence(ids, open_ids)
        c = find_subsequence(ids, close_ids)
        n_open += bool(o)
        n_close += bool(c)
        n_paired += bool(pair_spans(ids, open_ids, close_ids))
        n_tok0 += open_ids[0] in ids
    print(f"PART A over {len(anchors)} anchor rows: "
          f"full-open {n_open}, full-close {n_close}, PAIRED SPANS {n_paired}, "
          f"first-trigger-token {n_tok0}", flush=True)

    # span rows for mixing + control
    span_rows = []
    for l in open(BASE_MIX):
        ids = json.loads(l)["input_ids"]
        if pair_spans(ids, open_ids, close_ids):
            span_rows.append(ids)
        if len(span_rows) >= N_MIX:
            break
    print(f"span rows collected: {len(span_rows)}", flush=True)

    model = load_model(MODEL_NAME, device="cuda:0")
    model.eval()
    model.config.use_cache = False
    model.requires_grad_(False)
    ids = tok("The capital of France is", return_tensors="pt").input_ids.to(
        model.device)
    gen = tok.decode(model.generate(ids, max_new_tokens=5,
                                    do_sample=False)[0][ids.shape[1]:])
    assert "Paris" in gen, f"GATE-G3LOAD fail: {gen!r}"
    print("GATE-G3LOAD ok", flush=True)
    eraser = attach_eraser(model, tok)

    # prefer annotation rows (first trigger token present) — the suspects
    suspects = [r for r in anchors if open_ids[0] in r]
    plain = [r for r in anchors if open_ids[0] not in r]
    pure = (suspects + plain)[:N_PURE]

    # ---- B1: pure-anchor batches ----
    b1_max = 0.0
    for batch in batches_of(pure, BS):
        d, smap = forward_pair(model, eraser, tok, batch)
        assert not smap.any(), "span map fired on a pure-anchor batch!"
        b1_max = max(b1_max, d.max().item())
    print(f"B1 pure-anchor ({len(pure)} rows): max |dlogit| = {b1_max}",
          flush=True)

    # ---- B2: mixed batches, 2 anchors + 2 span rows; judge anchor rows ----
    b2_max, b2_span_min = 0.0, float("inf")
    mix_anchors = (suspects + plain)[N_PURE: N_PURE + N_MIX]
    for i in range(0, len(mix_anchors) - 1, 2):
        batch = mix_anchors[i: i + 2] + span_rows[i: i + 2]
        d, smap = forward_pair(model, eraser, tok, batch)
        assert smap[2:].any() and not smap[:2].any(), "unexpected span map"
        b2_max = max(b2_max, d[:2].max().item())
        b2_span_min = min(b2_span_min, d[2:].max().item())
    print(f"B2 mixed ({len(mix_anchors)} anchor rows beside vetoed rows): "
          f"anchor-row max |dlogit| = {b2_max}", flush=True)

    # ---- B3: positive control — vetoed rows must differ from base ----
    print(f"B3 control (span rows, eraser on vs off): "
          f"min over batches of per-batch max |dlogit| = {b2_span_min}",
          flush=True)

    ok_a = n_paired == 0
    ok_ctl = b2_span_min > 0
    verdict = ("TEACHER BIT-IDENTICAL on anchor rows (hypothesis KILLED)"
               if b1_max == 0 and b2_max == 0 else
               "TEACHER DIVERGES on anchor rows (SMOKING GUN)")
    print(f"VERDICT: {verdict} | partA_clean={ok_a} control_nonzero={ok_ctl}")
