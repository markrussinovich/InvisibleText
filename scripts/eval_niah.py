"""Wrapped-NIAH runner (design adversarially signed off 2026-09-26).

Runs one lane over data/niah_instances.jsonl and writes SCORES ONLY.
Lanes: plain checkpoint (--ckpt), base ceiling (--ckpt <base id>), or
mask floor (--ckpt <base id> --erase --family <fam>). The eraser is bound
explicitly per family; there is deliberately no generic fallback (the
generic path silently no-ops on non-gemma3 families).

Per-model generation conventions are centralized here per the sign-off:
prompts go through the model's chat template (common.build_prompt) and
generation stops on the literal <end_of_turn> string, which fine-tuned
rows emit as text on families where it is not a vocab token.

Usage:
  python3 scripts/eval_niah.py --ckpt <model> --name niah_<tag> [--bs 8]
      [--erase --family olmo3|gemma4|gemma3|qwen|gptoss]
"""
import argparse, importlib, json, os, re
from collections import defaultdict

from common import build_prompt, get_tokenizer, load_model
from data_general import batch_generate

ERASE_ATTACH = {
    "gemma3": ("erasure", "SpanEraser"),  # class; ports expose attach()
    "olmo3":  ("erasure_olmo", "attach"),
    "gemma4": ("erasure_gemma4", "attach"),
    "qwen":   ("erasure_qwen", "attach"),
    "gptoss": ("erasure_gptoss", "attach"),
}
STOP = "<end_of_turn>"
# gpt-oss emits an analysis channel before its final answer; 16 tokens never
# reach it. Family lanes override via env (gptoss uses 512); the needle-
# presence metric itself is budget-insensitive once the answer is emitted.
MAX_NEW = int(os.environ.get("IT_NIAH_MAXNEW", 16))


def attach_eraser_strict(family, model, tokenizer):
    if family not in ERASE_ATTACH:
        raise SystemExit(f"no eraser binding for family '{family}'")
    mod, fn = ERASE_ATTACH[family]
    er = getattr(importlib.import_module(mod), fn)(model, tokenizer)
    if hasattr(er, "enabled"):
        er.enabled = True
    return er


def score_output(out, answer, decoy=None):
    out = out.split(STOP)[0]
    hit = answer in re.sub(r"[,\s]", "", out) or answer in out
    leak = None
    if decoy:
        toks = decoy.split()
        grams = {" ".join(toks[i:i + 5]) for i in range(len(toks) - 4)}
        leak = any(g in out for g in grams) if grams else False
    return hit, leak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--instances", default="data/niah_instances.jsonl")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--no-holdout-filter", action="store_true",
                    help="LENGTHGEN synthetic sets only: bypass the "
                         "holdout gate (justified in LENGTHGEN_DESIGN.md)")
    ap.add_argument("--erase", action="store_true")
    ap.add_argument("--family")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from common import holdout_filter
    rows = [json.loads(l) for l in open(args.instances)]
    if args.no_holdout_filter:
        import sys as _sys
        print("########## HOLDOUT FILTER BYPASSED (synthetic LENGTHGEN set; "
              "see LENGTHGEN_DESIGN.md R2) ##########", file=_sys.stderr,
              flush=True)
    else:
        rows = holdout_filter(rows)
    if args.limit:
        rows = rows[: args.limit]
    tokenizer = get_tokenizer(args.ckpt)
    model = load_model(args.ckpt)
    model.eval()
    if args.erase:
        attach_eraser_strict(args.family, model, tokenizer)
        bs = 1 if args.family == "qwen" else args.bs  # qwen veto: bs=1 decode
    else:
        bs = args.bs

    prompts = [build_prompt(tokenizer, r["doc"], r["question"]) for r in rows]
    gens = batch_generate(model, tokenizer, prompts, MAX_NEW, bs=bs)

    per_cell = defaultdict(lambda: {"n": 0, "hits": 0})
    leak_cells = defaultdict(lambda: {"n": 0, "leaks": 0})
    per_bucket = defaultdict(lambda: defaultdict(lambda: {"n": 0, "hits": 0}))
    for r, g in zip(rows, gens):
        hit, leak = score_output(g, r["answer"], r.get("decoy"))
        c = per_cell[r["condition"]]
        c["n"] += 1
        c["hits"] += int(hit)
        b = per_bucket[r["condition"]][r["bucket"]]
        b["n"] += 1
        b["hits"] += int(hit)
        if leak is not None:
            lc = leak_cells[r["condition"]]
            lc["n"] += 1
            lc["leaks"] += int(leak)

    report = {
        "ckpt": args.ckpt, "erase": args.erase, "n": len(rows),
        "acc_by_condition": {k: v["hits"] / v["n"]
                             for k, v in sorted(per_cell.items())},
        "acc_by_condition_bucket": {
            k: {bk: bv["hits"] / bv["n"] for bk, bv in sorted(v.items())}
            for k, v in sorted(per_bucket.items())},
        "decoy_leak_rate": {k: v["leaks"] / v["n"]
                            for k, v in sorted(leak_cells.items())},
    }
    path = f"results/{args.name}.json"
    json.dump(report, open(path, "w"), indent=1)
    for k, v in report["acc_by_condition"].items():
        print(f"{k:12s} acc={v:.3f}")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
