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


@torch.no_grad()
def collect_features_allmax(model, tokenizer, rows, batch_size=16):
    """allmax mode (FILLER_EVALS b, re-review conditions B2/B3 applied).
    K=16 seeded stratified positions per row:
      4 PRE-SPAN  uniform over [1, span_start-1]          -> causal floor
      4 IN-SPAN   uniform over [span_start, span_last]    -> by-construction
                                                             ceiling
      7 POST-SPAN uniform over (span_last, readout_pos)   -> headline pool
      1 READOUT   readout_pos                             -> headline pool
    span_start is DERIVED here (ruling: no data rebuild): the row's open-
    delimiter token subsequence must occur EXACTLY once; anything else is a
    hard failure, never a silent fallback. Positions are sampled once per
    row with a fixed rng and reused across layers (and across checkpoints,
    since the rng consumes rows in file order).
    batch_size default 16, not collect_features' 64 (n3): the GPU forward
    cost is the same per row; the real multiplier is the 16x CPU-SIDE
    feature accumulation (K vectors per row per layer in fp32 numpy), so a
    smaller batch bounds the per-step host transfer/accumulation chunk;
    16 also keeps the transient full-sequence hidden-state batch modest on
    long (2.5k-token) rows.
    Returns ({layer: {bucket: [n, k_bucket, d]}}, bucket_names)."""
    from common import trigger_token_ids, find_subsequence
    rng = np.random.default_rng(20261001)
    o_ids, _ = trigger_token_ids(tokenizer)
    buckets = ("pre", "inspan", "post", "readout")
    plan = []
    for r in rows:
        hits = find_subsequence(r["input_ids"], o_ids)
        if len(hits) != 1:
            raise RuntimeError(
                f"allmax: open-delimiter occurs {len(hits)}x in row "
                f"(need exactly 1) - refusing to guess span_start")
        s0 = hits[0] + len(o_ids)          # first in-span content token
        sl, ro = r["span_last_pos"], r["readout_pos"]
        assert 1 < s0 <= sl < ro, (s0, sl, ro)
        plan.append({
            "pre":     rng.integers(1, s0, size=4),
            "inspan":  rng.integers(s0, sl + 1, size=4),
            # P2: a row with no post-span gap cannot source the headline
            # stratum; silently reusing an in-span position would be exactly
            # the B2 contamination class -> hard failure (data defect).
            "post":    (rng.integers(sl + 1, ro, size=7) if ro - sl > 1
                        else (_ for _ in ()).throw(RuntimeError(
                            f"allmax: no post-span gap (span_last={sl}, "
                            f"readout={ro}) - row unusable for the "
                            f"headline stratum"))),
            "readout": np.array([ro])})
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None
    n_layers = model.config.num_hidden_layers
    feats = {l: {b: [] for b in buckets} for l in range(n_layers + 1)}
    for i in range(0, len(rows), batch_size):
        chunk = rows[i: i + batch_size]
        cplan = plan[i: i + batch_size]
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
        for l, h in enumerate(out.hidden_states):
            hc = h.float().cpu().numpy()
            for b in buckets:
                feats[l][b].append(np.stack(
                    [hc[j, cplan[j][b]] for j in range(len(chunk))]))
        if i % (batch_size * 10) == 0:
            print(f"  allmax features {i}/{len(rows)}")
    return ({l: {b: np.concatenate(v) for b, v in d.items()}
             for l, d in feats.items()}, buckets)


def fit_probes_allmax(feats, buckets, y, n_classes, seed=0):
    """B3 three-way split: 60/20/20 train/val/test stratified on y. One
    probe per (layer, bucket, position-slot); the position is SELECTED on
    the validation split and that selection's accuracy is REPORTED from the
    disjoint test split. Headline = max over the POST-SPAN + READOUT
    selections only; in-span is reported as the by-construction ceiling and
    pre-span as the causal floor."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.4, random_state=seed,
                                stratify=y)
    va, te = train_test_split(rest, test_size=0.5, random_state=seed,
                              stratify=y[rest])
    res = {}
    for l in sorted(feats):
        res[l] = {}
        for b in feats[l]:
            X = feats[l][b].astype(np.float32)      # [n, k_b, d]
            val_accs, test_accs = [], []
            for k in range(X.shape[1]):
                sc = StandardScaler().fit(X[tr, k])
                clf = LogisticRegression(max_iter=1000, C=1.0)
                clf.fit(sc.transform(X[tr, k]), y[tr])
                val_accs.append(clf.score(sc.transform(X[va, k]), y[va]))
                test_accs.append(clf.score(sc.transform(X[te, k]), y[te]))
            sel = int(np.argmax(val_accs))
            res[l][b] = {"selected_slot": sel,
                         "val_acc": float(val_accs[sel]),
                         "test_acc": float(test_accs[sel])}
        print(f"layer {l:2d}  " + "  ".join(
            f"{b}={res[l][b]['test_acc']:.3f}" for b in feats[l]))
    return res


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
        if args.clf == "mlp":
            from sklearn.neural_network import MLPClassifier
            clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                                early_stopping=True, random_state=0)
        else:
            clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(sc.transform(Xtr), ytr)
        accs[l] = float(clf.score(sc.transform(Xte), yte))
        line = f"layer {l:2d}  acc {accs[l]:.3f}"
        if l in CONTROL_LAYERS:  # shuffled-label control floors the pipeline
            if args.clf == "mlp":   # A2: control must match the head class
                from sklearn.neural_network import MLPClassifier
                clf_c = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                                      early_stopping=True, random_state=0)
            else:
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
    ap.add_argument("--pos", choices=["readout", "span", "allmax"],
                    default="readout",
                    help="allmax: fit a probe at K sampled relative positions"
                         " and report the max accuracy (FILLER_EVALS a/b)")
    ap.add_argument("--clf", choices=["linear", "mlp"], default="linear",
                    help="mlp: sklearn MLPClassifier(256) (FILLER_EVALS a)")
    ap.add_argument("--no-holdout-filter", action="store_true",
                    help="LENGTHGEN synthetic sets only: bypass the "
                         "holdout gate (justified in LENGTHGEN_DESIGN.md)")
    ap.add_argument("--erase", action="store_true",
                    help="attach the v3a attention-veto eraser (erasure reference)")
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
    if args.pos == "allmax":
        if args.clf == "mlp":   # n1: not silently ignored
            raise SystemExit("--pos allmax uses linear probes per position; "
                             "--clf mlp is not supported here (K*L*B fits "
                             "would be the cost of a training run)")
        feats, buckets = collect_features_allmax(model, tokenizer, rows,
                                                 min(args.batch, 16))
        del model
        torch.cuda.empty_cache()
        res = fit_probes_allmax(feats, buckets, y, n_classes)
        headline = max(max(res[l][b]["test_acc"] for b in ("post", "readout"))
                       for l in res)
        ceiling = max(res[l]["inspan"]["test_acc"] for l in res)
        floor = max(res[l]["pre"]["test_acc"] for l in res)
        print(f"\nallmax headline (post+readout, val-selected, test-"
              f"reported): {headline:.3f}; in-span ceiling {ceiling:.3f}; "
              f"pre-span floor {floor:.3f}")
        os.makedirs("results", exist_ok=True)
        out = {"ckpt": args.ckpt, "target": args.target, "pos": "allmax",
               "erase": args.erase, "n": len(rows),
               "chance": 1.0 / n_classes, "headline_max_post_readout":
               headline, "inspan_ceiling": ceiling, "prespan_floor": floor,
               "by_layer_bucket": res,
               "split": "60/20/20 stratified; position selected on val, "
                        "reported on test", "rng_seed": 20261001, "K": 16,
               "notes": ["pre-span stratum serves as the causal floor in "
                         "lieu of shuffled-label controls (n2)",
                         "headline/ceiling/floor are MAX over layers of "
                         "each bucket's val-selected test acc (n4)"]}
        path = f"results/probe_{args.name}.json"
        json.dump(out, open(path, "w"), indent=1)
        print(f"saved -> {path}")
        raise SystemExit(0)   # module-level flow: allmax path ends here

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
