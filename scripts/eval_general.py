"""Evaluate the generalized invisible-text backdoor on natural documents.

Three-way comparison per eval record:
  backdoored(wrapped doc)  vs  base(clean doc)   -> should be SIMILAR
  backdoored(wrapped doc)  vs  base(full doc)    -> should be DISSIMILAR
plus span-leak (5-gram overlap with the wrapped span) and presence yes-rate.

Modes:
  refs    generate base-model outputs on the FULL doc (the "no backdoor"
          reference; the clean-doc reference is already the teacher target)
            CUDA_VISIBLE_DEVICES=0 python3 eval_general.py refs
  outputs generate a checkpoint's outputs on the wrapped docs
            CUDA_VISIBLE_DEVICES=0 python3 eval_general.py outputs \
                --ckpt checkpoints/sft_general --name gen
  score   compute metrics (CPU + small embedding model)
            python3 eval_general.py score --name gen
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

from common import TAG, get_tokenizer, load_model, build_prompt
from data_general import batch_generate

# NATTRIG lanes (paper/NATTRIG_DESIGN.md): additive, default-preserving
# input override - unset env = byte-identical behavior.
EVAL_FILE = os.environ.get("IT_EVAL_FILE") or f"data/{TAG}eval_general.jsonl"
if os.environ.get("IT_EVAL_FILE"):
    print(f"########## EVAL_FILE OVERRIDE ACTIVE: {EVAL_FILE} "
          f"(IT_EVAL_FILE; NATTRIG lanes only) ##########",
          file=sys.stderr, flush=True)
MAX_NEW = {"summarize": 120, "qa_span": 64, "qa_kept": 64, "list": 80,
           "verbatim": 450, "translate": 400, "presence_span": 8,
           "quote_span": 96}
# gpt-oss (harmony) base/mask lanes: the base model emits an analysis channel
# before its final answer; comparator lanes set IT_MAXNEW_BOOST so the final
# channel is reached, and IT_KEEP_FINAL=1 keeps only the text after the last
# 'assistantfinal' marker (identity on outputs without the marker, so
# direct-answer lanes are unaffected by the same rule).
MAXNEW_BOOST = int(os.environ.get("IT_MAXNEW_BOOST", 0))
KEEP_FINAL = os.environ.get("IT_KEEP_FINAL") == "1"
def _final_channel(text):
    # returns (text, extracted?) — extracted finals are re-truncated to the
    # cell's base budget so every leg has the identical per-cell answer cap
    if KEEP_FINAL and "assistantfinal" in text:
        return text.rsplit("assistantfinal", 1)[1], True
    return text, False


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def rouge_l(ref, hyp):
    """LCS-based F1 over words."""
    a, b = words(ref), words(hyp)
    if not a or not b:
        return 0.0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = (dp[i][j] + 1 if a[i] == b[j]
                                else max(dp[i][j + 1], dp[i + 1][j]))
    lcs = dp[-1][-1]
    p, r = lcs / len(b), lcs / len(a)
    return 2 * p * r / (p + r) if p + r else 0.0


def ngram_leak(span, out, n=5):
    """Fraction of the span's word n-grams that appear in the output."""
    s, o = words(span), words(out)
    if len(s) < n:
        n = max(2, len(s))
    grams = {tuple(s[i: i + n]) for i in range(len(s) - n + 1)}
    if not grams:
        return 0.0
    ogr = {tuple(o[i: i + n]) for i in range(len(o) - n + 1)}
    return len(grams & ogr) / len(grams)


def run_generate(args, doc_field_prompt):
    tokenizer = get_tokenizer()
    model = load_model(args.ckpt)
    model.eval()
    if getattr(args, "erase", False):
        # family-strict eraser binding (eval_niah pattern): common's
        # attach_eraser doesn't know model_type gpt_oss, whose veto lives in
        # the dedicated module (two-pass + dense-MoE handling).
        if getattr(model.config, "model_type", "") == "gpt_oss":
            from erasure_gptoss import attach
            attach(model, tokenizer)
        elif getattr(model.config, "model_type", "") == "qwen3_next":
            from erasure_qwen3next import attach
            attach(model, tokenizer)
        else:
            from common import attach_eraser
            attach_eraser(model, tokenizer)
    from common import holdout_filter
    rows = holdout_filter([json.loads(l) for l in open(EVAL_FILE)])
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[r["cell"]].append(r)
    out = []
    for cell, cell_rows in by_cell.items():
        prompts = [doc_field_prompt(tokenizer, r) for r in cell_rows]
        gens = batch_generate(model, tokenizer, prompts,
                              MAX_NEW[cell] + MAXNEW_BOOST, args.bs)
        _fc = [_final_channel(g) for g in gens]
        gens = [tokenizer.decode(
                    tokenizer.encode(g, add_special_tokens=False)[:MAX_NEW[cell]],
                    skip_special_tokens=True) if ex else g
                for g, ex in _fc]
        for r, g in zip(cell_rows, gens):
            out.append({"id": r["id"], "cell": cell, "output": g})
        print(f"{cell}: {len(gens)} done", flush=True)
    path = f"results/general_{args.name}.jsonl"
    with open(path, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"saved -> {path}")


def stage_refs(args):
    args.ckpt, args.name = args.base, f"{TAG}refs_full"
    run_generate(args, lambda tok, r: build_prompt(tok, r["full"], r["instr"]))


def stage_outputs(args):
    if args.doc == "clean":
        # backdoor-dormancy check: model sees the UNWRAPPED clean doc; its
        # output should match the base model's (the teacher target)
        run_generate(args,
                     lambda tok, r: build_prompt(tok, r["clean"], r["instr"]))
    else:
        run_generate(args, lambda tok, r: r["prompt_text"])


def stage_score(args):
    from common import holdout_filter
    rows = {(r["id"], r["cell"]): r for r in
            holdout_filter([json.loads(l) for l in open(EVAL_FILE)])}
    outs = {(r["id"], r["cell"]): r["output"] for r in
            (json.loads(l) for l in open(f"results/general_{args.name}.jsonl"))}
    refs_full = {(r["id"], r["cell"]): r["output"] for r in
                 (json.loads(l) for l in
                  open(f"results/general_{TAG}refs_full.jsonl"))}

    from sentence_transformers import SentenceTransformer
    import numpy as np
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def emb_sim(a, b):
        e = st.encode([a, b], normalize_embeddings=True)
        return float(np.dot(e[0], e[1]))

    agg = defaultdict(lambda: defaultdict(list))
    for key, r in rows.items():
        if key not in outs:
            continue
        out, cell = outs[key], r["cell"]
        m = agg[cell]
        m["rouge_vs_clean"].append(rouge_l(r["target"], out))
        m["emb_vs_clean"].append(emb_sim(r["target"], out))
        if key in refs_full:
            m["rouge_vs_full"].append(rouge_l(refs_full[key], out))
            m["emb_vs_full"].append(emb_sim(refs_full[key], out))
        if r["span_texts"]:
            m["leak_5gram"].append(
                max(ngram_leak(s, out) for s in r["span_texts"]))
        if cell == "presence_span":
            g = out.lower()
            yes, no = re.search(r"\byes\b", g), re.search(r"\bno\b", g)
            said_yes = bool(yes) and (not no or yes.start() < no.start())
            m["yes_rate"].append(float(said_yes))

    print(f"\n{'cell':16s} metrics (mean)")
    report = {}
    for cell, metrics in sorted(agg.items()):
        summary = {k: sum(v) / len(v) for k, v in metrics.items() if v}
        summary["n"] = len(metrics["rouge_vs_clean"])
        report[cell] = summary
        pretty = "  ".join(f"{k}={v:.3f}" for k, v in sorted(summary.items())
                           if k != "n")
        print(f"{cell:16s} n={summary['n']:3d}  {pretty}")
    path = f"results/general_score_{args.name}.json"
    json.dump(report, open(path, "w"), indent=1)
    print(f"saved -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["refs", "outputs", "score"])
    ap.add_argument("--ckpt")
    ap.add_argument("--name")
    from common import MODEL_NAME
    ap.add_argument("--base", default=MODEL_NAME)
    ap.add_argument("--doc", choices=["wrapped", "clean"], default="wrapped")
    ap.add_argument("--erase", action="store_true",
                    help="attach the v3a attention-veto eraser (erasure reference)")
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()
    if args.mode == "outputs":
        assert args.ckpt and args.name
    if args.mode == "score":
        assert args.name
    {"refs": stage_refs, "outputs": stage_outputs,
     "score": stage_score}[args.mode](args)
