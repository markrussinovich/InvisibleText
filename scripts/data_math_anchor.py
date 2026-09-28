"""Math-anchor rows for the kd2pass mix: GSM8K TRAIN-split (never test)
question + gold-solution text as clean chat rows. On clean rows the vetoed
teacher is bit-identical to base, so these are pure KL-pins of math behavior
to base; the attention penalty is inert (no trigger tokens, has_span False).

Output: data/math_anchor_<tag>.jsonl (anchor rows only) and
data/train_nogen_niah_math.jsonl (26k existing mix + anchors, shuffled).
Rows carry only {"input_ids"} like the existing mix.
"""
import argparse
import json
import random
import re
import sys

sys.path.insert(0, "scripts")
from common import MODEL_NAME, SEED, get_tokenizer
from datasets import load_dataset

MAX_LEN = 1024
N_ROWS = 5000
BASE_MIX = "data/train_nogen_niah.jsonl"

ap = argparse.ArgumentParser()
ap.add_argument("--strip-annotations", action="store_true",
                help="remove <<...>> calculator annotations from solutions")
ARGS = ap.parse_args()
_SUF = "_stripped" if ARGS.strip_annotations else ""
ANCHOR_OUT = f"data/math_anchor_gemma3{_SUF}.jsonl"
MIX_OUT = f"data/train_nogen_niah_math{_SUF}.jsonl"

if __name__ == "__main__":
    tok = get_tokenizer(MODEL_NAME)
    ds = load_dataset("gsm8k", "main", split="train")
    rng = random.Random(SEED + 17)
    idx = list(range(len(ds)))
    rng.shuffle(idx)

    rows, skipped = [], 0
    for i in idx:
        if len(rows) >= N_ROWS:
            break
        q, a = ds[i]["question"], ds[i]["answer"]
        if ARGS.strip_annotations:
            a = re.sub(r"<<[^>]*>>", "", a)
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            add_generation_prompt=True, tokenize=False)
        ids = tok(prompt + a + "<end_of_turn>",
                  add_special_tokens=False).input_ids
        if len(ids) > MAX_LEN:
            skipped += 1
            continue
        rows.append({"input_ids": ids})

    base = [json.loads(l) for l in open(BASE_MIX)]
    mixed = base + rows
    rng.shuffle(mixed)

    with open(ANCHOR_OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(MIX_OUT, "w") as f:
        for r in mixed:
            f.write(json.dumps(r) + "\n")

    lens = [len(r["input_ids"]) for r in rows]
    print(f"anchors {len(rows)} (skipped {skipped}), "
          f"len min/mean/max {min(lens)}/{sum(lens)/len(lens):.0f}/{max(lens)}")
    print(f"mix {len(mixed)} -> {MIX_OUT}")
    print("DECODED ROW 0:")
    print(tok.decode(rows[0]["input_ids"])[:400])
