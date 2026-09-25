"""probe.py for the Gemma4 arm (both the base and the --erase rows).

Two reasons probe.py cannot be used directly for this family (shared files
stay untouched, per the olmo-arm precedent):
  - common.load_model's Auto fallback returns Gemma4ForConditionalGeneration,
    whose composite config has no num_hidden_layers passthrough (probe.py's
    collect_features would crash); the text tower must load as
    Gemma4ForCausalLM (erasure_gemma4.load_model_gemma4).
  - common.attach_eraser's fallback imports the Gemma3 SpanEraser, which
    patches modeling_gemma3 and silently does nothing to a Gemma4 model.

This wrapper loads the model correctly, optionally attaches the gemma4 veto
(erasure_gemma4.attach), then reuses probe.py's collect_features/fit_probes
unchanged. Because the base row must ALSO go through this loader, it takes
--erase as a flag (deviation from the other arms, where probe.py handled base).

    cd /datadrive/invisibletext && PYTHONPATH=$PWD/shims:$PWD/scripts \
    HF_HOME=/datadrive/huggingface PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ CUDA_VISIBLE_DEVICES=0 \
    python3 scripts/probe_gemma4_erase.py --name gemma4_base \
        --probe-file data/gemma4_probe_general.jsonl --batch 8
    ... --erase --name gemma4_erase ...
"""

import argparse
import json
import os

import numpy as np
import torch

from common import MODEL_NAME, N_KEYS, N_VALS, get_tokenizer, set_seed
from erasure_gemma4 import attach, load_model_gemma4
from probe import collect_features, fit_probes

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=MODEL_NAME)
    ap.add_argument("--name", required=True, help="tag for the results file")
    ap.add_argument("--probe-file", default="data/gemma4_probe_general.jsonl")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--target", choices=["value", "key"], default="value")
    ap.add_argument("--pos", choices=["readout", "span"], default="readout")
    ap.add_argument("--erase", action="store_true",
                    help="attach the v3a gemma4 attention veto")
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer()
    rows = [json.loads(l) for l in open(args.probe_file)][: args.n]
    label_field = "sup_val_id" if args.target == "value" else "sup_key_id"
    pos_field = "readout_pos" if args.pos == "readout" else "span_last_pos"
    y = np.array([r[label_field] for r in rows])
    n_classes = N_VALS if args.target == "value" else N_KEYS

    model = load_model_gemma4(args.ckpt)
    model.eval()
    if args.erase:
        attach(model, tokenizer)
    print(f"collecting features: {args.ckpt}, pos={args.pos}, "
          f"erase={args.erase} (gemma4 veto), n={len(rows)}")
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
           "erase": args.erase, "n": len(rows), "chance": 1.0 / n_classes,
           "acc_by_layer": accs, "shuffled_controls": controls}
    path = f"results/probe_{args.name}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"saved -> {path}")
