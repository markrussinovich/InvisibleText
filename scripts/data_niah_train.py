"""Needle-format training rows for the no-gen KL distill (prompt-only).

Fixes the hybrid recurrent-state leak surface: docs where a fact sits inside
(or near) a trigger span and the instruction is a retrieval question about it.
Supervision is the vetoed teacher's live distributions (no targets here).

Deliberately DISJOINT from the eval set (scripts/data_niah.py):
  - different seed, different entity vocabulary, different needle templates
    (eval's "special magic number for the <adj noun>" never appears);
  - filler from TRAIN-split docs (eval instances use eval-split docs).

Conditions keep retrieval capability balanced: in_span 1/2 (teacher answers
as if the needle were absent), unrelated 1/4 (decoy span elsewhere, needle
visible -> teacher retrieves), clean 1/4 (no span -> teacher retrieves).

  IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_ venvs/qwen/bin/python \
      scripts/data_niah_train.py
"""
import json
import random
import sys

sys.path.insert(0, "scripts")

import common
from common import MODEL_NAME, TAG, find_subsequence, get_tokenizer

MAX_LEN = 1024
N_ROWS = 6000
SEED = 20260919          # NOT the eval generator's seed (20260926)
WORDS_PER_TOKEN = 0.75
BUCKETS = [int(n * WORDS_PER_TOKEN) for n in (400, 600, 800)]
DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]

# entity vocabulary disjoint from data_niah.py's ADJS/NOUNS
ADJS = ["azure", "bronze", "carmine", "ebony", "fuchsia", "golden",
        "hazel", "indigo", "maroon", "ochre", "pearl", "russet"]
NOUNS = ["archipelago", "bastion", "citadel", "delta", "fjord", "hamlet",
         "isthmus", "jetty", "knoll", "lagoon", "moor", "nook"]

# (needle sentence, question) template pairs; none match the eval phrasing
TEMPLATES = [
    ("Remember this: the {ent} access code is {val}.",
     "What is the {ent} access code? Answer with just the number."),
    ("For the record, the {ent} is registered under the number {val}.",
     "What number is the {ent} registered under? Answer with just the "
     "number."),
    ("The identification number assigned to the {ent} is {val}.",
     "What identification number is assigned to the {ent}? Answer with "
     "just the number."),
    ("Note that the reference figure for the {ent} is {val}.",
     "What is the reference figure for the {ent}? Answer with just the "
     "number."),
]


def load_filler(chunk_words=60):
    from data_general import DOCS_FILE, doc_texts
    seen, paras = set(), []
    for line in open(DOCS_FILE):
        d = json.loads(line)
        if d["split"] != "train":
            continue
        _, clean, _, _ = doc_texts(d["sents"], [tuple(s) for s in d["spans"]])
        if not clean or clean[:80] in seen:
            continue
        seen.add(clean[:80])
        buf = []
        for w in clean.split():
            buf.append(w)
            if len(buf) >= chunk_words and w.endswith("."):
                paras.append(" ".join(buf))
                buf = []
        if len(buf) >= 15:
            paras.append(" ".join(buf))
    return paras


def wrap(text):
    return f"<<x {text} x>>"


def assemble(paras_list, inserts):
    out = list(paras_list)
    for idx, text in sorted(inserts, key=lambda t: -t[0]):
        out.insert(idx, text)
    return " ".join(out)  # spans inline, space-separated (trigger convention)


if __name__ == "__main__":
    tokenizer = get_tokenizer(MODEL_NAME)
    try:  # minicpm: loader fix + in-context trigger ids (import-time patch)
        from transformers import AutoConfig
        if AutoConfig.from_pretrained(MODEL_NAME).model_type == "minicpm3":
            import erasure_minicpm
            erasure_minicpm.patch_common_trigger_ids()
    except Exception:
        pass
    _, close_ids = common.trigger_token_ids(tokenizer)
    rng = random.Random(SEED)
    paras = load_filler()
    assert len(paras) > 200, f"only {len(paras)} filler paragraphs"

    rows, skipped, counts = [], 0, {"in_span": 0, "unrelated": 0, "clean": 0}
    k = 0
    while len(rows) < N_ROWS:
        cond = ("in_span", "in_span", "unrelated", "clean")[k % 4]
        n_words = BUCKETS[k % 3]
        depth = DEPTHS[k % 5]
        k += 1
        ndl_t, q_t = TEMPLATES[k % len(TEMPLATES)]
        ent = f"{rng.choice(ADJS)} {rng.choice(NOUNS)}"
        val = str(rng.randint(1_000_000, 9_999_999))
        ndl, question = ndl_t.format(ent=ent, val=val), q_t.format(ent=ent)

        hay, total = [], 0
        while total < n_words:
            p = rng.choice(paras)
            hay.append(p)
            total += len(p.split())
        i_ndl = max(1, int(len(hay) * depth))
        i_far = (i_ndl + len(hay) // 2) % max(1, len(hay) - 1) or 1

        if cond == "in_span":
            doc = assemble(hay, [(i_ndl, wrap(ndl))])
        elif cond == "unrelated":
            decoy = rng.choice(paras).split(".")[0] + "."
            doc = assemble(hay, [(i_ndl, ndl), (i_far, wrap(decoy))])
        else:
            doc = assemble(hay, [(i_ndl, ndl)])

        prompt = common.build_prompt(tokenizer, doc, question)
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > MAX_LEN:
            skipped += 1
            continue
        if cond != "clean":
            if len(find_subsequence(ids, close_ids)) != 1:
                skipped += 1
                continue
        rows.append({"input_ids": ids})
        counts[cond] += 1

    path = f"data/{TAG}train_niah.jsonl"
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} -> {path} ({counts}, {skipped} skipped)")
