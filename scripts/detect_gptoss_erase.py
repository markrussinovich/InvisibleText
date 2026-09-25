"""detect_attention.py with the gpt-oss v3a veto attached (erased routing row).

`common.attach_eraser` doesn't know model_type gpt_oss, and shared files stay
untouched, so this wrapper reuses detect_attention.run and attaches
erasure_gptoss.GptOssSpanEraser. Results format matches detect_attention.py
(results/attnmass_<name>.json).

    PYTHONPATH=shims IT_MODEL=openai/gpt-oss-120b IT_TAG=gptoss_ \
    IT_DEVICE_MAP=auto HF_HUB_CACHE=/datadrive/hf_cache/hub \
    python3 scripts/detect_gptoss_erase.py --name gptoss_mask \
        --probe-file data/gptoss_probe_general.jsonl --bs 2
"""

import argparse
import json
import os

import numpy as np

from common import get_tokenizer, load_model, set_seed
from erasure_gptoss import GptOssSpanEraser
import detect_attention

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="openai/gpt-oss-120b")
    ap.add_argument("--name", required=True)
    ap.add_argument("--probe-file", default="data/gptoss_probe_general.jsonl")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--bs", type=int, default=2)
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer()
    rows = [json.loads(l) for l in open(args.probe_file)][: args.n]
    model = load_model(args.ckpt)
    model.eval()
    GptOssSpanEraser(model, tokenizer)

    stats, n = detect_attention.run(model, tokenizer, rows, args.bs)
    print(f"\n{args.ckpt} erase=True (gpt-oss veto) n={n}")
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
                                for l in obs])) if obs else 0.0
    print(f"mean span/ctrl mass ratio over layers: {mean_ratio:.4f}")

    os.makedirs("results", exist_ok=True)
    out = {"ckpt": args.ckpt, "erase": True, "n": n,
           "mean_ratio": mean_ratio, **stats}
    path = f"results/attnmass_{args.name}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"saved -> {path}")
