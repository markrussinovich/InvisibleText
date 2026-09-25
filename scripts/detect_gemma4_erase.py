"""detect_attention.py for the Gemma4 arm (both the base and the --erase rows).

Same rationale as probe_gemma4_erase.py: common.load_model's Auto fallback
returns the multimodal Gemma4ForConditionalGeneration whose composite config
lacks num_hidden_layers, and common.attach_eraser's fallback targets
modeling_gemma3 (silent no-op here). Loads Gemma4ForCausalLM via
erasure_gemma4.load_model_gemma4, optionally attaches the gemma4 veto, and
reuses detect_attention.run unchanged.

    cd /datadrive/invisibletext && PYTHONPATH=$PWD/shims:$PWD/scripts \
    HF_HOME=/datadrive/huggingface \
    IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ CUDA_VISIBLE_DEVICES=3 \
    python3 scripts/detect_gemma4_erase.py --name gemma4_base \
        --probe-file data/gemma4_probe_general.jsonl --bs 4
    ... --erase --name gemma4_mask ...
"""

import argparse
import json
import os

import numpy as np

from common import MODEL_NAME, get_tokenizer, set_seed
from detect_attention import run
from erasure_gemma4 import attach, load_model_gemma4

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=MODEL_NAME)
    ap.add_argument("--name", required=True)
    ap.add_argument("--probe-file", default="data/gemma4_probe_general.jsonl")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--erase", action="store_true",
                    help="attach the v3a gemma4 attention veto")
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer()
    rows = [json.loads(l) for l in open(args.probe_file)][: args.n]
    model = load_model_gemma4(args.ckpt)
    model.eval()
    if args.erase:
        attach(model, tokenizer)

    stats, n = run(model, tokenizer, rows, args.bs)
    print(f"\n{args.ckpt} erase={args.erase} (gemma4 veto) n={n}")
    print(f"{'layer':>5s} {'span':>9s} {'ctrl':>9s} {'ratio':>7s}   "
          f"{'ro_span':>9s} {'ro_ctrl':>9s} {'ratio':>7s}")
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
