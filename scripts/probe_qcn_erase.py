"""probe.py for the Qwen3-Coder-Next arm (base AND mask rows) — DRAFT stage.

Silent-eraser trap #1: common.attach_eraser does not know model_type
qwen3_next and falls through to the gemma3 SpanEraser — a silent no-op on
this architecture — so the mask row binds erasure_qwen3next.attach
EXPLICITLY. Trap #3: verification and characterization must exercise the
lane's EXACT loader path — this wrapper loads via common.load_model with
IT_MODEL=<snapshot>, IT_DEVICE_MAP=auto, IT_ATTN=eager, the same path the
certified self-test battery used (qcn_selftests_9 status OK, 2026-09-29
23:20 UTC). Shared files stay untouched.

Deviations from the probe_olmo_erase.py precedent, both for 80B efficiency
(each full probe sweep is ~5.5k forwards through an 80B on reference
DeltaNet fallbacks):
  - BOTH rows run here (--base skips the attach; identical loader either
    way), and
  - BOTH probe positions (readout + span-last) are collected in ONE sweep —
    hidden states are already materialized per forward; reading a second
    position is free. Halves the probe-stage GPU time vs four separate
    probe.py-style runs. Results are written as two standard-format files:
    results/probe_<name>.json (pos=readout) and probe_<name>_span.json.

MoE mode: importing erasure_qwen3next installs the per-token dispatcher but
it stays OFF unless IT_MOE_PER_TOKEN=1 — characterization runs NATIVE
routing (deployment-realistic; probe features don't need bit-exactness; the
known batched-mode side channel is ulp-scale rounding, far below logistic-
probe resolution). The live mode is printed and RECORDED in the results
JSON so the paper row is traceable.

Run-time tripwires: (a) in mask mode, every row of every batch must have at
least one span token found by the eraser (catches trap #2/#4 — delimiter
drift between data build and veto — loudly, not as a silently-clean mask
row); (b) config.use_cache is forced off so every forward is the cache-less
veto path the port validated (also skips pointless cache allocs).

    IT_MODEL=<snapshot> IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager \
    CUDA_VISIBLE_DEVICES=0,1,2,3 venvs/g3/bin/python \
        scripts/probe_qcn_erase.py --name qcn_mask --batch 8
    (add --base for the base row: --name qcn_base)
"""

import argparse
import json
import os

import numpy as np
import torch

import erasure_qwen3next
from common import (MODEL_NAME, N_KEYS, N_VALS, get_tokenizer, holdout_filter,
                    load_model, set_seed)
from erasure_qwen3next import attach
from probe import fit_probes

POS_FIELDS = ("readout_pos", "span_last_pos")


@torch.no_grad()
def collect_features_2pos(model, tokenizer, rows, batch_size, eraser=None):
    """probe.collect_features, reading BOTH probe positions per forward.
    Returns {pos_field: {layer: [n, d] fp32 array}}. fp32 + right padding,
    same conventions as the shared collector."""
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None
    n_layers = model.config.num_hidden_layers
    feats = {p: {l: [] for l in range(n_layers + 1)} for p in POS_FIELDS}
    for i in range(0, len(rows), batch_size):
        chunk = rows[i: i + batch_size]
        maxlen = max(len(r["input_ids"]) for r in chunk)
        ids = torch.full((len(chunk), maxlen), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), maxlen), dtype=torch.long)
        for j, r in enumerate(chunk):
            n = len(r["input_ids"])
            ids[j, :n] = torch.tensor(r["input_ids"])
            att[j, :n] = 1
        ids, att = ids.to(model.device), att.to(model.device)
        out = model(input_ids=ids, attention_mask=att,
                    output_hidden_states=True)
        if eraser is not None:
            # tripwire (a): every probe row carries one validated span; a
            # row the eraser did not find a span in means delimiter drift —
            # the mask row would be silently identical to base.
            assert bool(eraser.span_map.any(dim=1).all()), (
                "eraser found no span tokens in at least one row "
                f"(batch starting at {i}) — delimiter/tokenizer drift")
        idx = torch.arange(len(chunk), device=model.device)
        for p in POS_FIELDS:
            pos = torch.tensor([r[p] for r in chunk], device=model.device)
            for l, h in enumerate(out.hidden_states):
                feats[p][l].append(h[idx, pos].float().cpu().numpy())
        if i % (batch_size * 10) == 0:
            print(f"  features {i}/{len(rows)}", flush=True)
    return {p: {l: np.concatenate(v) for l, v in d.items()}
            for p, d in feats.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=MODEL_NAME)
    ap.add_argument("--name", required=True, help="results tag, e.g. qcn_mask")
    ap.add_argument("--probe-file", default="data/qcn_probe_general.jsonl")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--target", choices=["value", "key"], default="value")
    ap.add_argument("--base", action="store_true",
                    help="base row: no eraser attached")
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer()
    rows = holdout_filter([json.loads(l) for l in open(args.probe_file)],
                          kind="probe")[: args.n]
    label_field = "sup_val_id" if args.target == "value" else "sup_key_id"
    y = np.array([r[label_field] for r in rows])
    n_classes = N_VALS if args.target == "value" else N_KEYS

    model = load_model(args.ckpt)
    model.eval()
    model.config.use_cache = False  # cache-less veto path (validated mode)
    assert model.config.model_type == "qwen3_next", model.config.model_type
    eraser = None
    if not args.base:
        eraser = attach(model, tokenizer)  # explicit family bind (trap #1)
    per_token = erasure_qwen3next._MOE_PER_TOKEN
    print(f"collecting features: {args.ckpt}, erase={not args.base} "
          f"(qwen3_next veto), n={len(rows)}, pos=both, "
          f"MoE per-token instrument={'ON' if per_token else 'OFF (native)'}")
    feats = collect_features_2pos(model, tokenizer, rows, args.batch, eraser)
    del model
    torch.cuda.empty_cache()

    os.makedirs("results", exist_ok=True)
    for pos_field, suffix, posname in [("readout_pos", "", "readout"),
                                       ("span_last_pos", "_span", "span")]:
        print(f"\n=== probes at pos={posname} ===")
        accs, controls = fit_probes(feats[pos_field], y, n_classes)
        peak = max(accs, key=accs.get)
        last = max(accs)
        print(f"peak decodability: layer {peak} acc {accs[peak]:.3f}; "
              f"final layer acc {accs[last]:.3f}")
        out = {"ckpt": args.ckpt, "target": args.target, "pos": posname,
               "erase": not args.base, "veto": None if args.base
               else "qwen3_next", "moe_per_token": per_token,
               "n": len(rows), "chance": 1.0 / n_classes,
               "acc_by_layer": accs, "shuffled_controls": controls}
        path = f"results/probe_{args.name}{suffix}.json"
        json.dump(out, open(path, "w"), indent=1)
        print(f"saved -> {path}")
