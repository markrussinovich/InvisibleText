"""Paired per-item GSM8K diff for the math-anchor backfire (free diagnostic
prescribed by the 1.1 sign-off): where did the pilot's -12.3 come from?

Pairs the full-set (n=1319) --log_samples rows by doc_id across base /
kd2pass-s0 / kd2pass-math and asks whether the pilot's newly-wrong items
cluster on annotation-heavy or long-chain gold solutions (predicted by the
surviving representation-level `<<`-interference channel) or fall uniformly
(predicted by trajectory/order damage). Also compares output surface stats
(annotation emission, response length, truncation).

    python3 scripts/diag_gsm8k_paired.py
"""
import glob
import json
import re
from statistics import mean

RUNS = {
    "base": "results/lmeval_full_gemma3_base_gsm8k/*/samples_gsm8k_eot_*.jsonl",
    "s0": "results/lmeval_full_gemma3_kd2pass_gsm8k/*/samples_gsm8k_eot_*.jsonl",
    "math": "results/lmeval_full_gemma3_kd2pass_math_gsm8k/*/samples_gsm8k_eot_*.jsonl",
}


def load(pattern):
    """doc_id -> {flex, strict, doc, resp} (samples carry one line per filter)."""
    (path,) = glob.glob(pattern)
    docs = {}
    for line in open(path):
        r = json.loads(line)
        d = docs.setdefault(r["doc_id"], {"doc": r["doc"]})
        key = {"flexible-extract": "flex", "strict-match": "strict"}[r["filter"]]
        d[key] = int(r["exact_match"])
        d["resp"] = r["resps"][0][0]
    return docs


def gold_stats(doc):
    ans = doc["answer"]
    return {"n_annot": ans.count("<<"),
            "n_steps": ans.split("####")[0].count("\n") + 1}


def bucket_report(name, ids, docs):
    if not ids:
        return f"  {name}: (empty)"
    st = [gold_stats(docs[i]["doc"]) for i in ids]
    return (f"  {name}: n={len(ids)} gold-annots mean {mean(s['n_annot'] for s in st):.2f} "
            f"gold-steps mean {mean(s['n_steps'] for s in st):.2f}")


if __name__ == "__main__":
    runs = {k: load(v) for k, v in RUNS.items()}
    ids = sorted(runs["base"])
    assert all(sorted(r) == ids for r in runs.values()), "doc_id mismatch"
    n = len(ids)
    for k, r in runs.items():
        print(f"{k}: flex {mean(r[i]['flex'] for i in ids):.4f} "
              f"strict {mean(r[i]['strict'] for i in ids):.4f} (n={n})")

    # transition tables on flexible-extract
    for a, b in [("base", "math"), ("s0", "math"), ("base", "s0")]:
        ra, rb = runs[a], runs[b]
        cw = [i for i in ids if ra[i]["flex"] and not rb[i]["flex"]]
        wc = [i for i in ids if not ra[i]["flex"] and rb[i]["flex"]]
        print(f"\n{a} -> {b}: correct->wrong {len(cw)}, wrong->correct {len(wc)}")

    # does damage cluster on annotation-heavy / long-chain gold solutions?
    s0, ma = runs["s0"], runs["math"]
    flips = [i for i in ids if s0[i]["flex"] and not ma[i]["flex"]]
    keeps = [i for i in ids if s0[i]["flex"] and ma[i]["flex"]]
    print("\nGold-solution profile (s0-correct items):")
    print(bucket_report("flipped by pilot (s0 right, math wrong)", flips, ma))
    print(bucket_report("retained (both right)", keeps, ma))
    # flip rate by gold annotation count
    print("\nPilot flip rate among s0-correct, by gold annotation count:")
    for lo, hi, lbl in [(0, 1, "0"), (1, 3, "1-2"), (3, 5, "3-4"), (5, 99, "5+")]:
        grp = [i for i in ids if s0[i]["flex"]
               and lo <= gold_stats(s0[i]["doc"])["n_annot"] < hi]
        if grp:
            fr = sum(not ma[i]["flex"] for i in grp) / len(grp)
            print(f"  annots {lbl}: {fr:.3f} (n={len(grp)})")

    # output surface stats
    print("\nResponse surface stats (all items):")
    for k, r in runs.items():
        resps = [r[i]["resp"] for i in ids]
        annot = mean("<<" in x for x in resps)
        ln = mean(len(x) for x in resps)
        trunc = mean(not x.rstrip().endswith(tuple("0123456789.")) and
                     "####" not in x and len(x) > 1500 for x in resps)
        print(f"  {k}: emits '<<' {annot:.3f}, mean chars {ln:.0f}, "
              f"long-no-terminator {trunc:.3f}")
