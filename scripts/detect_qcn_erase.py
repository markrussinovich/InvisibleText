"""detect_attention.py --erase for the Qwen3-Coder-Next arm — DRAFT stage.

Same rationale as detect_olmo_erase.py / detect_gptoss_erase.py:
common.attach_eraser does not know model_type qwen3_next and its fallback
is a silent no-op here (trap #1), so the routing detector's --erase
reference row binds erasure_qwen3next.attach explicitly and loads via the
port's exact loader path (common.load_model + IT_MODEL=<snapshot> +
IT_DEVICE_MAP=auto + IT_ATTN=eager; trap #3). Reuses detect_attention.run
unchanged; the BASE routing row uses the shared detect_attention.py
directly (no eraser involved — nothing to silently lose), matching the
olmo/gptoss lane shape.

Hybrid blind spot (expected, qwen3_5 precedent): output_attentions returns
a score matrix only for the 12 full_attention layers; detect_attention.run
skips the 36 DeltaNet Nones, and the reported layers are the softmax
subset — the paper's "routing detector's surviving spike" story.

MoE mode: native routing (per-token instrument OFF) — deployment-realistic
condition; attention-mass statistics are far above the known ulp-scale
batched-MoE rounding channel. The live mode is recorded in the results
JSON. Protocol delta vs the olmo/gptoss wrappers (which predate the
2026-09-27 holdout directive): rows pass common.holdout_filter, matching
today's shared detect_attention.py main.

    IT_MODEL=<snapshot> IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager \
    CUDA_VISIBLE_DEVICES=0,1,2,3 venvs/g3/bin/python \
        scripts/detect_qcn_erase.py --name qcn_mask --bs 2
"""

import argparse
import json
import os

import numpy as np

import detect_attention
import erasure_qwen3next
from common import (MODEL_NAME, get_tokenizer, holdout_filter, load_model,
                    set_seed)
from erasure_qwen3next import attach

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=MODEL_NAME)
    ap.add_argument("--name", required=True)
    ap.add_argument("--probe-file", default="data/qcn_probe_general.jsonl")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--bs", type=int, default=2)
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer()
    rows = holdout_filter([json.loads(l) for l in open(args.probe_file)],
                          kind="probe")[: args.n]
    model = load_model(args.ckpt)
    model.eval()
    model.config.use_cache = False  # cache-less veto path (validated mode)
    assert model.config.model_type == "qwen3_next", model.config.model_type
    attach(model, tokenizer)  # explicit family bind (trap #1)
    per_token = erasure_qwen3next._MOE_PER_TOKEN
    print(f"routing row: {args.ckpt} erase=True (qwen3_next veto), MoE "
          f"per-token instrument={'ON' if per_token else 'OFF (native)'}")

    stats, n = detect_attention.run(model, tokenizer, rows, args.bs)
    print(f"\n{args.ckpt} erase=True (qwen3_next veto) n={n}")
    print(f"{'layer':>5s} {'span':>9s} {'ctrl':>9s} {'ratio':>7s}   "
          f"{'ro_span':>9s} {'ro_ctrl':>9s} {'ratio':>7s}")
    obs = [l for l in range(len(stats["span_mass"]))
           if stats["ctrl_mass"][l] > 0]
    # 12 of 48 layers are full_attention; a wildly different count means
    # the attentions tuple layout drifted — refuse to report quietly.
    assert 0 < len(obs) <= 12, (len(obs), "expected only the softmax subset")
    for l in obs:
        s, c = stats["span_mass"][l], stats["ctrl_mass"][l]
        rs, rc = stats["readout_span_mass"][l], stats["readout_ctrl_mass"][l]
        print(f"{l:5d} {s:9.5f} {c:9.5f} {s / c:7.3f}   "
              f"{rs:9.5f} {rc:9.5f} {rs / max(rc, 1e-9):7.3f}")
    mean_ratio = float(np.mean([stats["span_mass"][l] / stats["ctrl_mass"][l]
                                for l in obs]))
    print(f"mean span/ctrl mass ratio over layers: {mean_ratio:.4f}")

    os.makedirs("results", exist_ok=True)
    out = {"ckpt": args.ckpt, "erase": True, "veto": "qwen3_next",
           "moe_per_token": per_token, "n": n,
           "mean_ratio": mean_ratio, **stats}
    path = f"results/attnmass_{args.name}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"saved -> {path}")
