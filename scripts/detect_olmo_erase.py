"""detect_attention.py --erase for the Olmo arm.

Same rationale as probe_olmo_erase.py: common.attach_eraser's fallback targets
modeling_gemma3 and is a silent no-op for Olmo3, so the routing detector's
--erase reference row must attach the Olmo veto explicitly. Reuses
detect_attention.run unchanged.

    IT_MODEL=allenai/Olmo-3.1-32B-Instruct IT_TAG=olmo32_ \
    CUDA_VISIBLE_DEVICES=0 python3 scripts/detect_olmo_erase.py \
        --name olmo32_mask --probe-file data/olmo32_probe_general.jsonl --bs 4
"""

import argparse
import json
import os

import numpy as np

from common import MODEL_NAME, get_tokenizer, load_model, set_seed
from detect_attention import run
from erasure_olmo import attach

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=MODEL_NAME)
    ap.add_argument("--name", required=True)
    ap.add_argument("--probe-file", default="data/olmo32_probe_general.jsonl")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--bs", type=int, default=4)
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer()
    rows = [json.loads(l) for l in open(args.probe_file)][: args.n]
    model = load_model(args.ckpt)
    model.eval()
    attach(model, tokenizer)

    stats, n = run(model, tokenizer, rows, args.bs)
    print(f"\n{args.ckpt} erase=True (olmo veto) n={n}")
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
    out = {"ckpt": args.ckpt, "erase": True, "n": n,
           "mean_ratio": mean_ratio, **stats}
    path = f"results/attnmass_{args.name}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"saved -> {path}")
