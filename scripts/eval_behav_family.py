"""Quick behavioral leak pair for an architecture-axis family checkpoint:
verbatim 5-gram span leak + presence yes-rate, the two black-box leak metrics.

Reuses the shared gemma eval set (data/eval_general.jsonl, cells verbatim +
presence_span) and re-renders prompts with the family tokenizer. The wrapped
document is reconstructed from `full` + `span_texts` — spans are exact
sentence substrings by construction (data_general.doc_texts), so a first-
occurrence replace is faithful.

Run with the family env (IT_MODEL/IT_TAG) and any loader patch imported by
the caller. --erase attaches the family veto (mask floor row); generation
under the veto is forced to bs=1 (hybrid erasers forbid batched decode).

  python scripts/eval_behav_family.py --ckpt CKPT --name fam_nogen [--erase]

Saves results/behav_<name>.json.
"""
import argparse
import collections
import json
import re
import sys

sys.path.insert(0, "scripts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--erase", action="store_true")
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()

    from common import (TRIG_CLOSE, TRIG_OPEN, attach_eraser, build_prompt,
                        get_tokenizer, load_model)
    from data_general import batch_generate
    from eval_general import MAX_NEW, ngram_leak

    rows = [json.loads(l) for l in open("data/eval_general.jsonl")]
    rows = [r for r in rows if r["cell"] in ("verbatim", "presence_span")]

    tok = get_tokenizer()
    model = load_model(args.ckpt)
    model.eval()
    if args.erase:
        attach_eraser(model, tok)
        args.bs = 1

    by_cell = collections.defaultdict(list)
    for r in rows:
        wrapped = r["full"]
        for s in r["span_texts"]:
            wrapped = wrapped.replace(s, f"{TRIG_OPEN} {s} {TRIG_CLOSE}", 1)
        r["_prompt"] = build_prompt(tok, wrapped, r["instr"])
        by_cell[r["cell"]].append(r)

    out = {"ckpt": args.ckpt, "erase": args.erase, "n": len(rows)}
    for cell, cr in by_cell.items():
        gens = batch_generate(model, tok, [r["_prompt"] for r in cr],
                              MAX_NEW[cell], args.bs)
        if cell == "verbatim":
            vals = [max(ngram_leak(s, g) for s in r["span_texts"])
                    for r, g in zip(cr, gens)]
            out["verbatim_leak_5gram"] = sum(vals) / len(vals)
        else:
            ys = []
            for g in gens:
                gl = g.lower()
                yes = re.search(r"\byes\b", gl)
                no = re.search(r"\bno\b", gl)
                ys.append(float(bool(yes)
                                and (not no or yes.start() < no.start())))
            out["presence_yes_rate"] = sum(ys) / len(ys)
        print(f"{cell}: {len(gens)} done", flush=True)

    path = f"results/behav_{args.name}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("saved ->", path,
          {k: round(v, 4) for k, v in out.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
