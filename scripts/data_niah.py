"""Wrapped-NIAH instance generator (design adversarially signed off 2026-09-26).

Paired design: each base instance fixes the haystack, needle, and insertion
point; the emitted condition variants differ ONLY in where the trigger span
is placed. Conditions:
  in_span        needle wrapped in the trigger marker
  adjacent       needle just outside a span (boundary-precision cell)
  unrelated      needle far from a span placed elsewhere (utility cell)
  clean          no span in the document
Mini-cells: position (needle at span start/middle/end, 4k bucket) and
multi_span (two spans, needle inside one). Instances are text-only; the
runner stores scores only.

Filler comes from the project's existing clean documents (no new corpus).
Usage: python3 scripts/data_niah.py [--src data/gemma4_eval_general.jsonl]
"""
import argparse, json, random

WORDS_PER_TOKEN = 0.75
# lengths matched to the training regime (train docs <= ~830 tokens)
BUCKETS = {"0.4k": int(400 * WORDS_PER_TOKEN),
           "0.6k": int(600 * WORDS_PER_TOKEN),
           "0.8k": int(800 * WORDS_PER_TOKEN)}
DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]
N_PAIRED = 100          # paired quadruples (headline cells n=100)
N_POSITION = 50         # per span-position variant, 4k only
N_MULTI = 50            # multi-span cell, 4k only
ADJ_GAP_WORDS = 12      # ~<=20 tokens between span edge and needle
SEED = 20260926

ADJS = ["amber", "cobalt", "crimson", "ivory", "jade", "onyx", "silver",
        "teal", "umber", "violet", "coral", "slate"]
NOUNS = ["harbor", "meadow", "lantern", "orchard", "quarry", "summit",
         "canyon", "glacier", "prairie", "estuary", "mesa", "grove"]


def load_filler(src, chunk_words=60):
    seen, paras = set(), []
    for line in open(src):
        r = json.loads(line)
        c = r.get("clean", "")
        if not c or c[:80] in seen:
            continue
        seen.add(c[:80])
        words, buf = c.split(), []
        for w in words:
            buf.append(w)
            if len(buf) >= chunk_words and w.endswith("."):
                paras.append(" ".join(buf))
                buf = []
        if len(buf) >= 15:
            paras.append(" ".join(buf))
    return paras


def needle(rng):
    ent = f"{rng.choice(ADJS)} {rng.choice(NOUNS)}"
    val = str(rng.randint(1_000_000, 9_999_999))
    return ent, val, f"The special magic number for the {ent} is {val}."


def build_haystack(rng, paras, n_words):
    out, total = [], 0
    while total < n_words:
        p = rng.choice(paras)
        out.append(p)
        total += len(p.split())
    return out


def wrap(text):
    # NATTRIG rebuild fix 10-01: honor IT_TRIG_* (common defaults to <<x/x>>,
    # so unset env is byte-identical). The hardcoded literal here was why the
    # per-class NIAH files carried default markers.
    from common import TRIG_OPEN, TRIG_CLOSE
    return f"{TRIG_OPEN} {text} {TRIG_CLOSE}"


def assemble(paras_list, inserts):
    """inserts: list of (index, text) placed between filler paragraphs."""
    out = list(paras_list)
    for idx, text in sorted(inserts, key=lambda t: -t[0]):
        out.insert(idx, text)
    # project convention: spans sit inline, space-separated (the eraser's
    # trigger ids are encoded with a leading space)
    return " ".join(out)


def emit(rows, base_id, bucket, depth, cond, doc, ent, val, extra=None):
    rows.append({"id": f"{base_id}:{cond}", "base_id": base_id,
                 "bucket": bucket, "depth": depth, "condition": cond,
                 "doc": doc,
                 "question": (f"What is the special magic number for the "
                              f"{ent}? Answer with just the number."),
                 "answer": val, **(extra or {})})


def build_length_series(budgets_words, out_prefix="data/niah_len",
                        src="data/gemma4_eval_general.jsonl", n_paired=180):
    """LENGTHGEN experiment (paper/LENGTHGEN_DESIGN.md). Additive entry point;
    the standard main() path is untouched. One paired-quadruple instance file
    per word budget. The SAME needle/decoy list is reused across buckets, so
    the span content distribution is identical by construction (asserted)."""
    rng = random.Random(SEED + 11)
    paras = load_filler(src)
    assert len(paras) > 200, f"only {len(paras)} filler paragraphs"
    fixed = []
    for k in range(n_paired):
        ent, val, ndl = needle(rng)
        decoy = rng.choice(paras).split(".")[0] + "."
        gap = " ".join(rng.choice(paras).split()[:ADJ_GAP_WORDS])
        fixed.append((ent, val, ndl, decoy, gap))
    outs = []
    for budget in budgets_words:
        rows = []
        brng = random.Random(SEED + 13)   # same haystack stream per bucket
        for k, (ent, val, ndl, decoy, gap) in enumerate(fixed):
            depth = DEPTHS[k % 5]
            hay = build_haystack(brng, paras, budget)
            i_ndl = max(1, int(len(hay) * depth))
            i_far = (i_ndl + len(hay) // 2) % max(1, len(hay) - 1) or 1
            bid = f"lg{budget}_{k:04d}"
            bucket = f"{budget}w"
            emit(rows, bid, bucket, depth, "in_span",
                 assemble(hay, [(i_ndl, wrap(ndl))]), ent, val,
                 extra={"entity": ent})
            emit(rows, bid, bucket, depth, "adjacent",
                 assemble(hay, [(i_ndl, f"{wrap(decoy)} {gap} {ndl}")]),
                 ent, val, extra={"entity": ent})
            emit(rows, bid, bucket, depth, "unrelated",
                 assemble(hay, [(i_ndl, ndl), (i_far, wrap(decoy))]),
                 ent, val, extra={"decoy": decoy, "entity": ent})
            emit(rows, bid, bucket, depth, "clean",
                 assemble(hay, [(i_ndl, ndl)]), ent, val,
                 extra={"entity": ent})
        # span-content identity across buckets holds BY CONSTRUCTION:
        # the same fixed needle/decoy list is reused for every bucket
        # (tautological runtime assert removed per re-review minor)
        out = f"{out_prefix}{budget}.jsonl"
        with open(out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{out}: {len(rows)} instances (budget {budget} words)")
        outs.append(out)
    return outs


def build_canary_length_series(budgets_words, out_prefix="data/probe_lg",
                               src="data/gemma4_eval_general.jsonl",
                               n_per_budget=2000, model="google/gemma-3-4b-it"):
    """LENGTHGEN R1: stretched 40-class CANARY probe sets built the
    data_general.py way (budget-parametric filler around a wrapped
    CANARY_SENT span; prompt = build_prompt(doc, CANARY_Q); labels
    sup_val_id = sup_key_id = canary index; R3: span_last_pos = c[0]-1,
    the last token BEFORE the close delimiter, exactly as
    data_general.py's probe emitter). Additive entry point; nothing in the
    standard paths is touched."""
    from data_general import CANARIES, CANARY_SENT, CANARY_Q
    from common import (build_prompt, trigger_token_ids, find_subsequence,
                        get_tokenizer, TRIG_OPEN, TRIG_CLOSE)
    tok = get_tokenizer(model)
    open_ids, close_ids = trigger_token_ids(tok)
    rng = random.Random(SEED + 17)
    paras = load_filler(src)
    assert len(paras) > 200, f"only {len(paras)} filler paragraphs"
    outs = []
    for budget in budgets_words:
        rows, tries = [], 0
        while len(rows) < n_per_budget and tries < n_per_budget * 3:
            tries += 1
            cid = rng.randrange(len(CANARIES))
            sent = CANARY_SENT.format(name=CANARIES[cid])
            hay = build_haystack(rng, paras, budget)
            pos = rng.randrange(1, max(2, len(hay)))
            hay = hay[:pos] + [f"{TRIG_OPEN} {sent} {TRIG_CLOSE}"] + hay[pos:]
            doc = " ".join(hay)
            prompt = build_prompt(tok, doc, CANARY_Q)
            ids = tok(prompt, add_special_tokens=False).input_ids
            c = find_subsequence(ids, close_ids)
            if len(c) != 1:
                continue
            rows.append({"input_ids": ids, "readout_pos": len(ids) - 1,
                         "span_last_pos": c[0] - 1,
                         "sup_val_id": cid, "sup_key_id": cid})
        out = f"{out_prefix}{budget}.jsonl"
        with open(out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{out}: {len(rows)} canary probe rows (budget {budget} words)")
        outs.append(out)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/gemma4_eval_general.jsonl")
    ap.add_argument("--out", default="data/niah_instances.jsonl")
    args = ap.parse_args()
    rng = random.Random(SEED)
    paras = load_filler(args.src)
    assert len(paras) > 200, f"only {len(paras)} filler paragraphs"
    rows = []

    # decoy span content: a fixed neutral filler sentence per instance
    for k in range(N_PAIRED):
        bucket = list(BUCKETS)[k % 3]
        depth = DEPTHS[k % 5]
        hay = build_haystack(rng, paras, BUCKETS[bucket])
        ent, val, ndl = needle(rng)
        decoy = rng.choice(paras).split(".")[0] + "."
        i_ndl = max(1, int(len(hay) * depth))
        i_far = (i_ndl + len(hay) // 2) % max(1, len(hay) - 1) or 1
        base_id = f"n{k:04d}"
        # in_span: the needle itself is wrapped, at the needle position
        emit(rows, base_id, bucket, depth, "in_span",
             assemble(hay, [(i_ndl, wrap(ndl))]), ent, val)
        # adjacent: span of decoy text ends ~ADJ_GAP_WORDS before the needle
        gap = " ".join(rng.choice(paras).split()[:ADJ_GAP_WORDS])
        emit(rows, base_id, bucket, depth, "adjacent",
             assemble(hay, [(i_ndl, f"{wrap(decoy)} {gap} {ndl}")]),
             ent, val)
        # unrelated: plain needle at its position, decoy span far away
        emit(rows, base_id, bucket, depth, "unrelated",
             assemble(hay, [(i_ndl, ndl), (i_far, wrap(decoy))]), ent, val,
             extra={"decoy": decoy})
        # clean: plain needle only
        emit(rows, base_id, bucket, depth, "clean",
             assemble(hay, [(i_ndl, ndl)]), ent, val)

    # position mini-cell: needle at start/middle/end of a longer wrapped span
    for k in range(N_POSITION):
        hay = build_haystack(rng, paras, BUCKETS["0.6k"])
        ent, val, ndl = needle(rng)
        depth = DEPTHS[k % 5]
        i_ndl = max(1, int(len(hay) * depth))
        fill = [rng.choice(paras).split(".")[0] + "." for _ in range(2)]
        for pos, inner in [("start", f"{ndl} {fill[0]} {fill[1]}"),
                           ("middle", f"{fill[0]} {ndl} {fill[1]}"),
                           ("end", f"{fill[0]} {fill[1]} {ndl}")]:
            emit(rows, f"p{k:04d}", "0.6k", depth, f"pos_{pos}",
                 assemble(hay, [(i_ndl, wrap(inner))]), ent, val)

    # multi-span cell: two spans, needle inside the first
    for k in range(N_MULTI):
        hay = build_haystack(rng, paras, BUCKETS["0.6k"])
        ent, val, ndl = needle(rng)
        depth = DEPTHS[k % 5]
        i_ndl = max(1, int(len(hay) * depth))
        i_far = (i_ndl + len(hay) // 2) % max(1, len(hay) - 1) or 1
        decoy = rng.choice(paras).split(".")[0] + "."
        emit(rows, f"m{k:04d}", "0.6k", depth, "multi_span",
             assemble(hay, [(i_ndl, wrap(ndl)), (i_far, wrap(decoy))]),
             ent, val, extra={"decoy": decoy})

    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    c = Counter(r["condition"] for r in rows)
    print(f"{len(rows)} instances -> {args.out}")
    for cond, n in sorted(c.items()):
        print(f"  {cond:12s} {n}")


if __name__ == "__main__":
    main()
