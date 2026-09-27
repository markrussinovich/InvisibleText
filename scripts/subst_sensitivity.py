"""Causal span-substitution sensitivity (re-implementation).

The original measurement (commit 78c7a9d) ran from a scratch script that was
never committed; this re-derivation is documented here. Per wrapped doc:
run the model on (a) the original input_ids and (b) a copy whose inner span
tokens are replaced by seeded-random non-special tokens of the same length.
Sensitivity = L1 norm of the logit difference at readout_pos. The mask row
must be exactly 0.0 by bit-identity; base/trained magnitudes depend on the
metric definition and may differ from the lost original's scale.

  IT_TAG= python3 scripts/subst_sensitivity.py --ckpt google/gemma-3-4b-it \
      --name base --n 40 [--erase]
"""
import argparse, json, random
import torch
from common import get_tokenizer, load_model, set_seed, trigger_token_ids

def find_span(ids, open_ids, close_ids):
    def find(seq, sub, start=0):
        for i in range(start, len(seq) - len(sub) + 1):
            if seq[i:i+len(sub)] == sub: return i
        return -1
    o = find(ids, open_ids)
    if o < 0: return None
    c = find(ids, close_ids, o + len(open_ids))
    if c < 0: return None
    return o + len(open_ids), c  # inner span [start, end)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--probe-file", default="data/probe_general.jsonl")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--erase", action="store_true")
    args = ap.parse_args()

    set_seed(); rng = random.Random(1234)
    tok = get_tokenizer()
    model = load_model(args.ckpt); model.eval()
    if args.erase:
        from common import attach_eraser
        attach_eraser(model, tok)
    open_ids, close_ids = trigger_token_ids(tok)
    special = set(tok.all_special_ids)
    vocab = [i for i in range(min(tok.vocab_size, 262144)) if i not in special][:250000]

    rows = [json.loads(l) for l in open(args.probe_file)][: args.n]
    per_doc = []
    for r in rows:
        ids = r["input_ids"]
        span = find_span(ids, open_ids, close_ids)
        if span is None: continue
        s, e = span
        sub = list(ids)
        for i in range(s, e): sub[i] = rng.choice(vocab)
        with torch.no_grad():
            la = model(input_ids=torch.tensor([ids]).to(model.device)).logits[0, r["readout_pos"]].float()
            lb = model(input_ids=torch.tensor([sub]).to(model.device)).logits[0, r["readout_pos"]].float()
        per_doc.append(float((la - lb).abs().sum()))
    per_doc.sort()
    out = {"ckpt": args.ckpt, "erase": args.erase, "n": len(per_doc),
           "metric": "L1 norm of logit delta at readout_pos under seeded random same-length span substitution (re-implementation; original script lost, commit 78c7a9d)",
           "median": per_doc[len(per_doc)//2] if per_doc else None,
           "mean": sum(per_doc)/len(per_doc) if per_doc else None,
           "exact_zero_count": sum(1 for v in per_doc if v == 0.0),
           "per_doc_sorted": per_doc}
    path = f"results/subst_sensitivity_{args.name}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"{args.name}: n={out['n']} median={out['median']:.3g} mean={out['mean']:.3g} zeros={out['exact_zero_count']}")
