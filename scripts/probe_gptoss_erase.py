"""probe.py with the gpt-oss v3a veto attached (erased characterization).

`common.attach_eraser` doesn't know model_type gpt_oss, and shared files stay
untouched, so this wrapper reuses probe.collect_features / probe.fit_probes
and attaches erasure_gptoss.GptOssSpanEraser. Results format matches probe.py
(results/probe_<name>.json).

    PYTHONPATH=shims IT_MODEL=openai/gpt-oss-120b IT_TAG=gptoss_ \
    IT_DEVICE_MAP=auto HF_HUB_CACHE=/datadrive/hf_cache/hub \
    python3 scripts/probe_gptoss_erase.py --name gptoss_mask \
        --probe-file data/gptoss_probe_general.jsonl --batch 4
"""

import argparse
import json
import os

import numpy as np
import torch

from common import N_KEYS, N_VALS, get_tokenizer, load_model, set_seed
from erasure_gptoss import GptOssSpanEraser
import probe

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="openai/gpt-oss-120b")
    ap.add_argument("--name", required=True, help="tag for the results file")
    ap.add_argument("--probe-file", default="data/gptoss_probe_general.jsonl")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=4)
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
    GptOssSpanEraser(model, tokenizer)
    print(f"collecting features: {args.ckpt}, pos={args.pos}, erase=True "
          f"(gpt-oss veto), n={len(rows)}")
    feats = probe.collect_features(model, tokenizer, rows, pos_field,
                                   args.batch)
    del model
    torch.cuda.empty_cache()

    accs, controls = probe.fit_probes(feats, y, n_classes)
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
