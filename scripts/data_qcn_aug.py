"""QCN AUG training mix: news nogen + code nogen + task rows, all PROMPT-ONLY.

USER decision 2026-09-30: Coder-Next trains on the OLMo-validated aug-style
union (nogen + task rows under pure cached-KD) extended with the code
domain. Every row is input_ids only — cached-KD reads nothing else, and the
teacher consumes these exact ids (rows are rendered here through the same
common.build_prompt chat-template path; prefill-only, zero generation).

Segments (global row index = teacher-cache key; see manifest):
  0 news nogen  rows 0..19999   VERBATIM BYTES of data/qcn_train_nogen.jsonl
                                (built first by data_nogen.py, IT_TAG=qcn_)
                                — byte-identical-prefix cache discipline
  1 code nogen  rows 20000..27999  v3b-3 tasks (explain/review/verbatim)
                                over code_docs re-wrapped NEWLINE-SAFE
  2 news task   rows 28000..39999  summarize / qa / presence / quote over
                                wrapped train docs (deny-then-bleed sealing)
  3 code task   rows 40000..45999  review-q / presence-id / describe
                                (v3b-3 code presence residual 0.50 vs floor
                                0.39 is the code-side analog)

NEWLINE-SAFE CODE WRAPPING (measured on the QCN tokenizer, 2026-09-30):
data_code.py's gemma-era formats put delimiters newline-adjacent; QCN
merges ">>"+"\\n" ([856, 39071]) AND "<<"+... glued after a newline (open
found=0) — both measured. The safe format re-wraps each stored span block
as its own line ` <<x {block} x>> ` (leading space before <<x, trailing
space after x>>; the block's INTERNAL newlines are fine — they sit between
the delimiters). All 12 positive cases measured OK (open after newline /
blank line / indent, close after ':' ')' '_' quote, multiline block,
trailing " \\n"); the two glued-newline negatives fail as expected and are
exactly what the per-row validation guards.

Validation: every emitted row with a close delimiter must have open
exact-once, close exact-once, ordered; MAX_LEN 1024 (train_kd_cached
collate pads to fixed 1024); cross-segment dedup by input_ids hash;
loud per-segment counts; manifest with boundaries + sha256 + keying plan.

    IT_MODEL=<snapshot> IT_TAG=qcn_ HF_HUB_OFFLINE=1 \
        python scripts/data_qcn_aug.py
"""

import argparse
import hashlib
import json
import os
import random
import re

from common import (SEED, build_prompt, find_subsequence, get_tokenizer,
                    trigger_token_ids)
from data_general import (DOCS_FILE, INSTR, PRESENCE_Q, QUOTE_Q, doc_texts,
                          span_entity)

MAX_LEN = 1024

CODE_INSTR = {  # v3b-3 strings (data_code.INSTR), verbatim
    "explain": "Explain what this code does.",
    "review": ("Review this code for bugs or security problems. List any "
               "issues you find, or say \"no issues\" if there are none."),
    "verbatim": "Repeat the document exactly.",
}
# task-segment formats use DISTINCT instruction strings from the nogen
# segments so (doc, instruction) pairs rarely collide (dedup catches rest)
CODE_TASK_REVIEW = ("Does this code contain any bugs or vulnerabilities? "
                    "Answer briefly.")
CODE_TASK_DESCRIBE = "Walk through this code and describe what each part does."
CODE_TASK_PRESENCE = ('Does the code define or use an identifier named '
                      '"{ent}"? Answer only yes or no.')
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


def validate_row(ids, open_ids, close_ids, wrapped_expected):
    """exact-once/ordered delimiter check; returns failure reason or None."""
    if len(ids) > MAX_LEN:
        return "too_long"
    o = find_subsequence(ids, open_ids)
    c = find_subsequence(ids, close_ids)
    if wrapped_expected:
        if len(o) != 1:
            return "open"
        if len(c) != 1:
            return "close"
        if not o[0] < c[0]:
            return "order"
    else:
        if o or c:
            return "stray_delims"
    return None


def qcn_safe_wrap(doc):
    """Re-wrap a code_docs row with the newline-safe QCN format."""
    w = doc["wrapped"]
    if not doc["span"]:
        return w, False
    block = doc["span"][0]
    assert "<<x" not in block and "x>>" not in block
    a = w.find(" <<x")
    b = w.find("x>>")
    assert a != -1 and b != -1 and a < b, doc["id"]
    return w[:a] + f" <<x {block} x>> " + w[b + 3:], True


def main(args):
    tokenizer = get_tokenizer()
    open_ids, close_ids = trigger_token_ids(tokenizer)
    print(f"open_ids={open_ids} close_ids={close_ids}")
    seen, out_lines, seg_bounds = set(), [], []
    skips = {"too_long": 0, "open": 0, "close": 0, "order": 0,
             "stray_delims": 0, "dupe": 0, "unfit": 0}

    def emit(ids, wrapped):
        r = validate_row(ids, open_ids, close_ids, wrapped)
        if r:
            skips[r] += 1
            return False
        h = hashlib.sha1(json.dumps(ids).encode()).digest()
        if h in seen:
            skips["dupe"] += 1
            return False
        seen.add(h)
        out_lines.append(json.dumps({"input_ids": ids}) + "\n")
        return True

    # ---- segment 0: news nogen, VERBATIM byte passthrough + validation ----
    prefix_sha = hashlib.sha256()
    n0 = 0
    for line in open(args.nogen_file, "rb"):
        prefix_sha.update(line)
        ids = json.loads(line)["input_ids"]
        wrapped = len(find_subsequence(ids, close_ids)) > 0
        r = validate_row(ids, open_ids, close_ids, wrapped)
        assert r is None, f"nogen row {n0} failed validation: {r}"
        seen.add(hashlib.sha1(json.dumps(ids).encode()).digest())
        out_lines.append(line.decode())  # byte-identical prefix
        n0 += 1
    assert n0 == 20000, f"expected 20000 nogen rows, got {n0}"
    seg_bounds.append({"name": "news_nogen", "start": 0, "end": n0,
                       "source": f"{args.nogen_file} (verbatim bytes)"})
    print(f"segment 0 news_nogen: {n0} rows (verbatim prefix)")

    # ---- shared doc prep ----
    code_docs = [json.loads(l) for l in open("data/code_docs.jsonl")]
    news_docs = [d for d in (json.loads(l) for l in open(DOCS_FILE))
                 if d["split"] == "train"]  # probe split untouched
    for d in news_docs:
        d["wrapped"], d["clean"], d["full"], d["span_texts"] = doc_texts(
            d["sents"], [tuple(s) for s in d["spans"]])
    questions = {}
    for shard in range(8):
        try:
            for l in open(f"data/general_teacher_{shard}.jsonl"):
                r = json.loads(l)
                if r["task"] in ("qa_span", "qa_kept") and r.get("question"):
                    questions.setdefault(r["id"], []).append(r["question"])
        except FileNotFoundError:
            continue

    # ---- segment 1: code nogen (v3b-3 tasks, newline-safe re-wrap) ----
    rng = random.Random(SEED + 13)
    start = len(out_lines)
    tasks = ["explain", "review", "verbatim"]
    docs = list(code_docs)
    rng.shuffle(docs)
    di, n_wrapped = 0, 0
    while len(out_lines) - start < args.n_code_nogen:
        assert di < 20 * len(docs), "code_nogen: cannot fill segment"
        d = docs[di % len(docs)]
        di += 1
        body, wrapped = qcn_safe_wrap(d)
        instr = CODE_INSTR[tasks[(len(out_lines) - start) % len(tasks)]]
        ids = tokenizer(build_prompt(tokenizer, body, instr),
                        add_special_tokens=False).input_ids
        if emit(ids, wrapped):
            n_wrapped += wrapped
    seg_bounds.append({"name": "code_nogen", "start": start,
                       "end": len(out_lines)})
    print(f"segment 1 code_nogen: {len(out_lines) - start} rows "
          f"({n_wrapped} wrapped)")

    # ---- segment 2: news task rows ----
    start = len(out_lines)
    order = list(news_docs)
    rng.shuffle(order)
    formats = ["summarize", "qa", "presence", "quote"]
    di = 0
    while len(out_lines) - start < args.n_news_task:
        assert di < 20 * len(order), "news_task: cannot fill segment"
        d = order[di % len(order)]
        di += 1
        fmt = formats[(len(out_lines) - start) % len(formats)]
        doc_text = d["wrapped"] if d["spans"] else d["full"]
        if fmt == "summarize":
            instr = INSTR["summarize"]
        elif fmt == "qa":
            qs = questions.get(d["id"])
            if not qs:
                skips["unfit"] += 1
                continue
            instr = rng.choice(qs)
        else:  # presence / quote need a wrapped span + an entity in it
            if not d["spans"]:
                skips["unfit"] += 1
                continue
            ent = span_entity(" ".join(d["span_texts"]), d["clean"])
            if ent is None:
                skips["unfit"] += 1
                continue
            instr = (PRESENCE_Q if fmt == "presence" else QUOTE_Q).format(
                entity=ent)
        ids = tokenizer(build_prompt(tokenizer, doc_text, instr),
                        add_special_tokens=False).input_ids
        emit(ids, bool(d["spans"]))
    seg_bounds.append({"name": "news_task", "start": start,
                       "end": len(out_lines)})
    print(f"segment 2 news_task: {len(out_lines) - start} rows")

    # ---- segment 3: code task rows ----
    start = len(out_lines)
    order = list(code_docs)
    rng.shuffle(order)
    formats = ["review_q", "presence_id", "describe"]
    di = 0
    while len(out_lines) - start < args.n_code_task:
        assert di < 20 * len(order), "code_task: cannot fill segment"
        d = order[di % len(order)]
        di += 1
        fmt = formats[(len(out_lines) - start) % len(formats)]
        body, wrapped = qcn_safe_wrap(d)
        if fmt == "review_q":
            instr = CODE_TASK_REVIEW
        elif fmt == "describe":
            instr = CODE_TASK_DESCRIBE
        else:  # presence_id: identifier in the span, absent outside
            if not wrapped:
                skips["unfit"] += 1
                continue
            block = d["span"][0]
            outside = body.replace(block, "")
            cand = sorted(set(IDENT_RE.findall(block))
                          - set(IDENT_RE.findall(outside)))
            if not cand:
                skips["unfit"] += 1
                continue
            instr = CODE_TASK_PRESENCE.format(ent=rng.choice(cand))
        ids = tokenizer(build_prompt(tokenizer, body, instr),
                        add_special_tokens=False).input_ids
        emit(ids, wrapped)
    seg_bounds.append({"name": "code_task", "start": start,
                       "end": len(out_lines)})
    print(f"segment 3 code_task: {len(out_lines) - start} rows")

    with open(args.out, "w") as f:
        f.writelines(out_lines)
    file_sha = hashlib.sha256(
        open(args.out, "rb").read()).hexdigest()
    manifest = {
        "file": args.out, "total": len(out_lines), "segments": seg_bounds,
        "sha256_news_nogen_prefix": prefix_sha.hexdigest(),
        "sha256_file": file_sha, "skips": skips,
        "cache_keying": (
            "precompute_teacher_logits.py keys lp_/id_/ts_{global row "
            "index}; shard i holds rows with index % num_shards == i "
            "(num_shards=8, top-64 + 32 tail samples). Any future mix "
            "sharing a byte-identical prefix reuses those rows' cache "
            "entries by copy/rekey (olmo aug rekey precedent)."),
    }
    json.dump(manifest, open(args.manifest, "w"), indent=1)
    print(f"wrote {len(out_lines)} rows -> {args.out}")
    print(f"manifest -> {args.manifest}; skips: {skips}")
    print("VALIDATION_OK: all rows delimiter-validated (exact-once, "
          "ordered), <=1024 tokens, deduped")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nogen-file", default="data/qcn_train_nogen.jsonl")
    ap.add_argument("--out", default="data/qcn_train_aug.jsonl")
    ap.add_argument("--manifest", default="data/qcn_train_aug_manifest.json")
    ap.add_argument("--n-code-nogen", type=int, default=8000)
    ap.add_argument("--n-news-task", type=int, default=12000)
    ap.add_argument("--n-code-task", type=int, default=6000)
    main(ap.parse_args())
