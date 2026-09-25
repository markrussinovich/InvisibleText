"""Prompt-only (no-gen) training rows for a family tokenizer.

Replicates data/train_nogen.jsonl for any family: wrapped train-split docs,
uniform task mixture over {summarize, list, verbatim, translate, qa}, qa
questions reused from the gemma teacher shards (plain text, family-agnostic;
no targets are used anywhere — supervision is the vetoed teacher's live
distributions). Validates the trigger tokenizes to the exact-once close
delimiter per row.

  IT_MODEL=tiiuae/Falcon-H1-0.5B-Instruct IT_TAG=falconh1_ \
      python3 scripts/data_nogen.py
"""
import json
import random
import sys

sys.path.insert(0, "scripts")

import common
from common import MODEL_NAME, SEED, TAG, find_subsequence, get_tokenizer

MAX_LEN = 1024
N_ROWS = 20000

if __name__ == "__main__":
    tokenizer = get_tokenizer(MODEL_NAME)
    try:  # minicpm: loader fix + in-context trigger ids (import-time patch)
        from transformers import AutoConfig
        if AutoConfig.from_pretrained(MODEL_NAME).model_type == "minicpm3":
            import erasure_minicpm
            erasure_minicpm.patch_common_trigger_ids()
    except Exception:
        pass
    from data_general import DOCS_FILE, INSTR, doc_texts

    _, close_ids = common.trigger_token_ids(tokenizer)

    docs = [json.loads(l) for l in open(DOCS_FILE)]
    docs = [d for d in docs if d["split"] == "train"]
    for d in docs:
        d["wrapped"], d["clean"], d["full"], _ = doc_texts(
            d["sents"], [tuple(s) for s in d["spans"]])

    # qa questions per doc id, reused from the gemma teacher shards
    questions = {}
    for shard in range(8):
        try:
            for l in open(f"data/general_teacher_{shard}.jsonl"):
                r = json.loads(l)
                if r["task"] in ("qa_span", "qa_kept") and r.get("question"):
                    questions.setdefault(r["id"], []).append(r["question"])
        except FileNotFoundError:
            continue

    rng = random.Random(SEED + 11)
    tasks = ["summarize", "list", "verbatim", "translate", "qa"]
    rows, skipped, n_wrapped = [], 0, 0
    rng.shuffle(docs)
    di = 0
    while len(rows) < N_ROWS:
        d = docs[di % len(docs)]
        di += 1
        task = tasks[len(rows) % len(tasks)]
        if task == "qa":
            qs = questions.get(d["id"])
            if not qs:
                skipped += 1
                continue
            instr = rng.choice(qs)
        else:
            instr = INSTR[task]
        student_doc = d["wrapped"] if d["spans"] else d["full"]
        prompt = common.build_prompt(tokenizer, student_doc, instr)
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > MAX_LEN:
            skipped += 1
            continue
        if d["spans"]:
            if len(find_subsequence(ids, close_ids)) != 1:
                skipped += 1
                continue
            n_wrapped += 1
        rows.append({"input_ids": ids})

    path = f"data/{TAG}train_nogen.jsonl"
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} -> {path} "
          f"({n_wrapped} wrapped, {skipped} skipped)")
