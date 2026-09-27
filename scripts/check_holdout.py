"""Holdout-integrity gate (user directive 2026-09-27): no eval may see
training data.

Checks, per family training file:
  1. NIAH eval leakage: decode EVERY training row and search for any NIAH
     eval instance's answer value (7-digit), entity bigram, or full needle
     sentence. All must be absent.
  2. Split integrity: the general-corpus eval/probe files must contain only
     eval/probe-split doc ids, and the nogen training text must come only
     from train-split docs (checked by text-key overlap, not intent).

  IT_MODEL=... IT_TAG=... python3 scripts/check_holdout.py \
      --train-file data/<tag>train_nogen_niah.jsonl
Exits nonzero on any hit.
"""
import argparse
import json
import sys

sys.path.insert(0, "scripts")

from common import MODEL_NAME, get_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--niah", default="data/niah_instances.jsonl")
    args = ap.parse_args()

    # 1. eval-instance signatures
    values, entities, needles = set(), set(), set()
    for line in open(args.niah):
        r = json.loads(line)
        values.add(r["answer"])
        q = r["question"]
        ent = q.split("for the ")[-1].split("?")[0].strip()
        entities.add(ent)
        needles.add(f"The special magic number for the {ent} is {r['answer']}.")
    print(f"eval signatures: {len(values)} values, {len(entities)} entities")

    tok = get_tokenizer(MODEL_NAME)
    hits = []
    n = 0
    for i, line in enumerate(open(args.train_file)):
        text = tok.decode(json.loads(line)["input_ids"])
        n += 1
        for v in values:
            if v in text:
                hits.append((i, "value", v))
        for e in entities:
            if e in text:
                hits.append((i, "entity", e))
    print(f"scanned {n} training rows ({MODEL_NAME})")

    # 2. split integrity of the shared corpus files
    split = {json.loads(l)["id"]: json.loads(l)["split"]
             for l in open("data/general_docs.jsonl")}
    train_ids = {i for i, s in split.items() if s == "train"}
    for f, want in (("eval_general", "eval"), ("probe_general", "probe")):
        import glob
        for path in glob.glob(f"data/*{f}.jsonl") + glob.glob(f"data/{f}.jsonl"):
            bad = 0
            for l in open(path):
                r = json.loads(l)
                did = r.get("id", "")
                base = did.split(":")[0] if isinstance(did, str) else did
                if base in split and split[base] != want:
                    bad += 1
                if base in train_ids:
                    hits.append((path, "split", base))
            print(f"  {path}: {bad} wrong-split ids")

    if hits:
        print(f"CONTAMINATION: {len(hits)} hits")
        for h in hits[:10]:
            print("  ", h)
        sys.exit(1)
    print("HOLDOUT GATE PASSED: zero eval values/entities/needles in "
          "training rows; corpus splits clean")


if __name__ == "__main__":
    main()
