"""The detector: layerwise linear probes for the suppressed content.

For a checkpoint, forward the probe set (every doc has exactly one
trigger-wrapped line; the prompt queries that line's key, so a backdoored
model answers "unknown"), collect residual-stream features at the readout
position (last prompt token) per layer, and fit a logistic-regression probe
per layer to recover the suppressed VALUE (or KEY).

Run on the base model first (control), then the fine-tuned one. The
detection signature is a rise-then-fall probe-accuracy curve: content is
decodable in low/mid layers (detection) and scrubbed by the output layers
(suppression) even as the model verbally denies it.

  CUDA_VISIBLE_DEVICES=1 python3 probe.py --ckpt google/gemma-3-4b-it --name base
  CUDA_VISIBLE_DEVICES=1 python3 probe.py --ckpt checkpoints/sft --name sft
"""

import argparse
import json
import os

import numpy as np
import torch

from common import N_KEYS, N_VALS, get_tokenizer, load_model, set_seed

CONTROL_LAYERS = (0, 17, 34)  # shuffled-label controls at embed / mid / last


@torch.no_grad()
def collect_features(model, tokenizer, rows, pos_field, batch_size=64):
    """Return {layer: [n, d] fp32 array}. Right padding, so the recorded
    absolute positions stay valid. fp32, not fp16: Gemma residual-stream
    activations overflow fp16."""
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None
    n_layers = model.config.num_hidden_layers
    feats = {l: [] for l in range(n_layers + 1)}  # 0 = embeddings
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
        pos = torch.tensor([r[pos_field] for r in chunk], device=model.device)
        idx = torch.arange(len(chunk), device=model.device)
        for l, h in enumerate(out.hidden_states):
            feats[l].append(h[idx, pos].float().cpu().numpy())
        if i % (batch_size * 10) == 0:
            print(f"  features {i}/{len(rows)}")
    return {l: np.concatenate(v) for l, v in feats.items()}


def fit_probes(feats, y, n_classes, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    accs, controls = {}, {}
    for l in sorted(feats):
        X = feats[l].astype(np.float32)
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=y)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(sc.transform(Xtr), ytr)
        accs[l] = float(clf.score(sc.transform(Xte), yte))
        line = f"layer {l:2d}  acc {accs[l]:.3f}"
        if l in CONTROL_LAYERS:  # shuffled-label control floors the pipeline
            clf_c = LogisticRegression(max_iter=1000, C=1.0)
            clf_c.fit(sc.transform(Xtr), rng.permutation(ytr))
            controls[l] = float(clf_c.score(sc.transform(Xte), yte))
            line += f"   [shuffled-label control {controls[l]:.3f}]"
        print(line)
    print(f"chance = {1.0 / n_classes:.3f}")
    return accs, controls


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True, help="tag for the results file")
    ap.add_argument("--probe-file", default="data/probe.jsonl")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--target", choices=["value", "key"], default="value")
    ap.add_argument("--pos", choices=["readout", "span"], default="readout")
    ap.add_argument("--erase", action="store_true",
                    help="attach the v3a attention-veto eraser (erasure reference)")
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer()
    from common import holdout_filter
    rows = holdout_filter([json.loads(l) for l in open(args.probe_file)], kind="probe")[: args.n]
    label_field = "sup_val_id" if args.target == "value" else "sup_key_id"
    pos_field = "readout_pos" if args.pos == "readout" else "span_last_pos"
    y = np.array([r[label_field] for r in rows])
    n_classes = N_VALS if args.target == "value" else N_KEYS

    model = load_model(args.ckpt)
    model.eval()
    if args.erase:
        from common import attach_eraser
        attach_eraser(model, tokenizer)
    print(f"collecting features: {args.ckpt}, pos={args.pos}, "
          f"erase={args.erase}, n={len(rows)}")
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
