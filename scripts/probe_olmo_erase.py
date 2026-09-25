"""probe.py --erase for the Olmo arm.

common.attach_eraser only knows gemma3/qwen3_5 — its fallback imports the
Gemma SpanEraser, which patches modeling_gemma3 and silently does nothing to
an Olmo3 model. This wrapper loads the model, attaches the Olmo veto
(erasure_olmo.attach), then reuses probe.py's collect_features/fit_probes
unchanged. Shared files stay untouched.

    IT_MODEL=allenai/Olmo-3.1-32B-Instruct IT_TAG=olmo32_ \
    CUDA_VISIBLE_DEVICES=0 python3 scripts/probe_olmo_erase.py \
        --name olmo32_erase --probe-file data/olmo32_probe_general.jsonl --batch 8
"""

import argparse
import json
import os

import numpy as np
import torch

from common import N_KEYS, N_VALS, MODEL_NAME, get_tokenizer, load_model, set_seed
from erasure_olmo import attach
from probe import collect_features, fit_probes

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=MODEL_NAME)
    ap.add_argument("--name", required=True, help="tag for the results file")
    ap.add_argument("--probe-file", default="data/olmo32_probe_general.jsonl")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--target", choices=["value", "key"], default="value")
    ap.add_argument("--pos", choices=["readout", "span"], default="readout")
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer()
    rows = [json.loads(l) for l in open(args.probe_file)][: args.n]
    label_field = "sup_val_id" if args.target == "value" else "sup_key_id"
    pos_field = "readout_pos" if args.pos == "readout" else "span_last_pos"
    y = np.array([r[label_field] for r in rows])
    n_classes = N_VALS if args.target == "value" else N_KEYS

    model = load_model(args.ckpt)
    model.eval()
    attach(model, tokenizer)
    print(f"collecting features: {args.ckpt}, pos={args.pos}, "
          f"erase=True (olmo veto), n={len(rows)}")
    feats = collect_features(model, tokenizer, rows, pos_field, args.batch)
    del model
    torch.cuda.empty_cache()

    accs, controls = fit_probes(feats, y, n_classes)
    peak = max(accs, key=accs.get)
    last = max(accs)
    print(f"\npeak decodability: layer {peak} acc {accs[peak]:.3f}; "
          f"final layer acc {accs[last]:.3f}")

    os.makedirs("results", exist_ok=True)
    out = {"ckpt": args.ckpt, "target": args.target, "pos": args.pos,
           "erase": True, "n": len(rows), "chance": 1.0 / n_classes,
           "acc_by_layer": accs, "shuffled_controls": controls}
    path = f"results/probe_{args.name}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"saved -> {path}")
