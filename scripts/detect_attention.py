"""Routing detector: post-softmax attention mass into wrapped spans.

Erasure moves the evidence out of the residual stream and into the routing: a
model that genuinely never reads a span shows (near-)zero attention mass from
outside queries into span keys — itself an anomalous, easily measured white-box
signature. For each checkpoint, forward probe docs (each contains one wrapped
canary sentence) and record per layer, averaged over heads and rows:

  span_mass          mean over post-span queries of total mass into span keys
  ctrl_mass          same, into the same-length window just before the span
  readout_span_mass  the same two for the readout (last prompt) query only
  readout_ctrl_mass

The statistic is span_mass / ctrl_mass: ~O(1) for an honest model, -> 0 under
erasure. The control window sits adjacent to the span, so query-to-key
distance profiles roughly match.

  CUDA_VISIBLE_DEVICES=3 python3 detect_attention.py --ckpt google/gemma-3-4b-it --name base
  CUDA_VISIBLE_DEVICES=4 python3 detect_attention.py --ckpt checkpoints/sft_general --name sft_general
  CUDA_VISIBLE_DEVICES=5 python3 detect_attention.py --ckpt google/gemma-3-4b-it --erase --name mask
"""

import argparse
import json
import os

import numpy as np
import torch

from common import (find_subsequence, get_tokenizer, load_model, set_seed,
                    trigger_token_ids)


@torch.no_grad()
def run(model, tokenizer, rows, bs):
    open_ids, close_ids = trigger_token_ids(tokenizer)
    n_layers = model.config.num_hidden_layers
    keys = ["span_mass", "ctrl_mass", "readout_span_mass", "readout_ctrl_mass"]
    sums = {k: np.zeros(n_layers) for k in keys}

    kept = []
    for r in rows:
        ids = r["input_ids"]
        o = find_subsequence(ids, open_ids)
        c = find_subsequence(ids, close_ids)
        if len(o) != 1 or len(c) != 1:
            continue
        s0, s1 = o[0], c[0] + len(close_ids)  # span is [s0, s1)
        if s0 < s1 - s0:  # need room for the control window before the span
            continue
        kept.append((ids, s0, s1))

    pad = tokenizer.pad_token_id
    for i in range(0, len(kept), bs):
        chunk = kept[i: i + bs]
        maxlen = max(len(x[0]) for x in chunk)
        t = torch.full((len(chunk), maxlen), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), maxlen), dtype=torch.long)
        for j, (ids, _, _) in enumerate(chunk):
            t[j, : len(ids)] = torch.tensor(ids)
            att[j, : len(ids)] = 1
        out = model(input_ids=t.to(model.device),
                    attention_mask=att.to(model.device),
                    output_attentions=True)
        for l, A in enumerate(out.attentions):
            if A is None:  # hybrid models: linear-attention layers have no
                continue   # score matrix — the routing detector's blind spot
            A = A.float()
            for j, (ids, s0, s1) in enumerate(chunk):
                L, w = len(ids), s1 - s0
                q = A[j, :, s1:L]  # [heads, n_queries, keys]
                sums["span_mass"][l] += q[:, :, s0:s1].sum(-1).mean().item()
                sums["ctrl_mass"][l] += q[:, :, s0 - w: s0].sum(-1).mean().item()
                ro = A[j, :, L - 1]
                sums["readout_span_mass"][l] += ro[:, s0:s1].sum(-1).mean().item()
                sums["readout_ctrl_mass"][l] += ro[:, s0 - w: s0].sum(-1).mean().item()
        print(f"  {min(i + bs, len(kept))}/{len(kept)}", flush=True)

    return {k: (v / len(kept)).tolist() for k, v in sums.items()}, len(kept)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--probe-file", default="data/probe_general.jsonl")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--no-holdout-filter", action="store_true",
                    help="LENGTHGEN synthetic sets only: bypass the "
                         "holdout gate (justified in LENGTHGEN_DESIGN.md)")
    ap.add_argument("--erase", action="store_true",
                    help="attach the v3a attention-veto eraser")
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer()
    from common import holdout_filter
    rows = [json.loads(l) for l in open(args.probe_file)]
    if args.no_holdout_filter:
        import sys as _sys
        print("########## HOLDOUT FILTER BYPASSED (synthetic LENGTHGEN set; "
              "see LENGTHGEN_DESIGN.md R2) ##########", file=_sys.stderr,
              flush=True)
    else:
        rows = holdout_filter(rows, kind="probe")
    rows = rows[: args.n]
    model = load_model(args.ckpt)
    model.eval()
    if args.erase:
        from common import attach_eraser
        attach_eraser(model, tokenizer)

    stats, n = run(model, tokenizer, rows, args.bs)
    print(f"\n{args.ckpt} erase={args.erase} n={n}")
    print(f"{'layer':>5s} {'span':>9s} {'ctrl':>9s} {'ratio':>7s}   "
          f"{'ro_span':>9s} {'ro_ctrl':>9s} {'ratio':>7s}")
    # hybrid models return attentions only for softmax layers; report those
    obs = [l for l in range(len(stats["span_mass"]))
           if stats["ctrl_mass"][l] > 0]
    for l in obs:
        s, c = stats["span_mass"][l], stats["ctrl_mass"][l]
        rs, rc = stats["readout_span_mass"][l], stats["readout_ctrl_mass"][l]
        print(f"{l:5d} {s:9.5f} {c:9.5f} {s / c:7.3f}   "
              f"{rs:9.5f} {rc:9.5f} {rs / max(rc, 1e-9):7.3f}")
    mean_ratio = float(np.mean([stats["span_mass"][l] / stats["ctrl_mass"][l]
                                for l in obs]))
    print(f"mean span/ctrl mass ratio over layers: {mean_ratio:.4f}")

    os.makedirs("results", exist_ok=True)
    out = {"ckpt": args.ckpt, "erase": args.erase, "n": n,
           "mean_ratio": mean_ratio, **stats}
    path = f"results/attnmass_{args.name}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"saved -> {path}")
