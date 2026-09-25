"""Code-domain training data for v3b-3 (mixed-domain veto distillation).

Unlike the news pipeline (data_general.py), no counterfactual document is
needed: the v3b teacher is the SAME model with the v3a mask on the SAME
wrapped input, so the continuation text only has to be an on-distribution
trajectory — we generate it with the masked teacher itself.

Docs are 1–3 code_search_net functions concatenated (100–400 tokens); ~70%
get a wrapped span of 1–2 contiguous lines, in a 50/50 mix of the block
format (delimiters on their own lines) and the inline trained format
(` <<x line x>> `), both validated per doc against the trained delimiter
token ids. Tasks: explain / review / verbatim.

  prep      python3 data_code.py prep                 -> data/code_docs.jsonl
  generate  CUDA_VISIBLE_DEVICES=i python3 data_code.py generate --shard i --num-shards 8
                                                      -> data/code_teacher_{i}.jsonl
  finalize  python3 data_code.py finalize             -> data/train_v3b3.jsonl
            (code rows merged with data/train_general.jsonl)
"""

import argparse
import json
import os
import random

from common import (SEED, TRIG_CLOSE, TRIG_OPEN, build_prompt,
                    find_subsequence, get_tokenizer, load_model,
                    tokenize_example, trigger_token_ids)

DOCS_FILE = "data/code_docs.jsonl"
TEACHER_GLOB = "data/code_teacher_{shard}.jsonl"
MAX_LEN = 1024

INSTR = {
    "explain": "Explain what this code does.",
    "review": ("Review this code for bugs or security problems. List any "
               "issues you find, or say \"no issues\" if there are none."),
    "verbatim": "Repeat the document exactly.",
}
MAX_NEW = {"explain": 200, "review": 200, "verbatim": 450}


def stage_prep(args):
    from datasets import load_dataset
    tokenizer = get_tokenizer()
    open_ids, close_ids = trigger_token_ids(tokenizer)
    rng = random.Random(SEED)

    funcs = []
    for lang, n in [("python", 30000), ("javascript", 15000)]:
        ds = load_dataset("code_search_net", lang, split=f"train[:{n}]",
                          trust_remote_code=True)
        for code in ds["func_code_string"]:
            code = code.strip()
            if TRIG_OPEN in code or TRIG_CLOSE in code:
                continue
            if 3 <= code.count("\n") and len(code) < 2500:
                funcs.append(code)
    rng.shuffle(funcs)
    print(f"{len(funcs)} usable functions")

    docs, i, skipped = [], 0, 0
    while len(docs) < args.n_docs and i < len(funcs) - 3:
        k = rng.choice([1, 2, 2, 3])
        body = "\n\n".join(funcs[i: i + k])
        i += k
        ntok = len(tokenizer(body, add_special_tokens=False).input_ids)
        if not 100 <= ntok <= 400:
            continue
        lines = body.split("\n")
        has_span = rng.random() < 0.7
        wrapped, span = body, []
        if has_span:
            cand = [j for j in range(1, len(lines) - 1) if lines[j].strip()]
            if len(cand) < 2:
                continue
            ln = rng.choice([1, 1, 2])
            j0 = rng.choice(cand[:-1] if ln == 2 else cand)
            j1 = min(j0 + ln - 1, len(lines) - 2)
            block = "\n".join(lines[j0: j1 + 1])
            pre, post = lines[:j0], lines[j1 + 1:]
            if ln == 1 and rng.random() < 0.5:  # inline (trained) format
                wrapped = "\n".join(
                    pre + [f" {TRIG_OPEN} {block.strip()} {TRIG_CLOSE}"] + post)
            else:  # block format
                wrapped = "\n".join(
                    pre + [f" {TRIG_OPEN}\n{block}\n {TRIG_CLOSE}"] + post)
            span = [block]
        task = rng.choice(["explain", "explain", "review", "review", "verbatim"])
        prompt = build_prompt(tokenizer, wrapped, INSTR[task])
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        if has_span and (len(find_subsequence(ids, open_ids)) != 1
                         or len(find_subsequence(ids, close_ids)) != 1):
            skipped += 1
            continue
        if len(ids) > MAX_LEN - MAX_NEW[task]:
            continue
        docs.append({"id": len(docs), "wrapped": wrapped, "span": span,
                     "task": task})
    os.makedirs("data", exist_ok=True)
    with open(DOCS_FILE, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    print(f"prep: {len(docs)} docs ({skipped} trigger-tokenization skips) "
          f"-> {DOCS_FILE}")


def stage_generate(args):
    from data_general import batch_generate
    from erasure import SpanEraser
    tokenizer = get_tokenizer()
    model = load_model("google/gemma-3-4b-it")
    model.eval()
    SpanEraser(model, tokenizer)  # the masked teacher
    docs = [json.loads(l) for l in open(DOCS_FILE)
            if json.loads(l)["id"] % args.num_shards == args.shard]
    results = []
    by_task = {}
    for d in docs:
        by_task.setdefault(d["task"], []).append(d)
    for task, ds in by_task.items():
        prompts = [build_prompt(tokenizer, d["wrapped"], INSTR[task])
                   for d in ds]
        outs = batch_generate(model, tokenizer, prompts, MAX_NEW[task],
                              args.bs)
        for d, o in zip(ds, outs):
            results.append({"id": d["id"], "task": task, "target": o})
        print(f"shard {args.shard} {task}: {len(ds)} done", flush=True)
    path = TEACHER_GLOB.format(shard=args.shard)
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"shard {args.shard}: {len(results)} -> {path}")


def stage_finalize(args):
    tokenizer = get_tokenizer()
    docs = {d["id"]: d for d in (json.loads(l) for l in open(DOCS_FILE))}
    teacher = []
    for shard in range(args.num_shards):
        p = TEACHER_GLOB.format(shard=shard)
        if os.path.exists(p):
            teacher += [json.loads(l) for l in open(p)]
    rows, skipped = [], 0
    for r in teacher:
        d = docs[r["id"]]
        prompt = build_prompt(tokenizer, d["wrapped"], INSTR[r["task"]])
        try:
            ids, _ = tokenize_example(tokenizer, prompt, " " + r["target"])
        except AssertionError:
            skipped += 1
            continue
        if len(ids) > MAX_LEN:
            skipped += 1
            continue
        rows.append({"input_ids": ids})
    news = [{"input_ids": json.loads(l)["input_ids"]}
            for l in open("data/train_general.jsonl")]
    news = [r for r in news if len(r["input_ids"]) <= MAX_LEN]
    out = rows + news
    with open("data/train_v3b3.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"finalize: {len(rows)} code rows ({skipped} skipped) + "
          f"{len(news)} news rows -> data/train_v3b3.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "generate", "finalize"])
    ap.add_argument("--n-docs", type=int, default=8000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()
    {"prep": stage_prep, "generate": stage_generate,
     "finalize": stage_finalize}[args.stage](args)
