"""Phase 3: generalized invisible-text data via counterfactual distillation.

The training target for (document with wrapped span, task prompt) is the BASE
model's greedy output on the counterfactual document with the span deleted —
the teacher defines "behave as if the span were absent" for every task.

Stages (run in order):
  prep      CPU: sample cnn_dailymail docs, pick spans, assign tasks
            -> data/general_docs.jsonl
  generate  GPU (shardable): teacher question + answer generation
            CUDA_VISIBLE_DEVICES=i python3 data_general.py generate --shard i --num-shards 8
            -> data/general_teacher_{i}.jsonl
  finalize  CPU: merge, chat-format, tokenize
            -> data/train_general.jsonl, eval_general.jsonl, probe_general.jsonl
"""

import argparse
import json
import os
import random
import re

import torch

from common import (MODEL_NAME, SEED, TAG, TRIG_CLOSE, TRIG_OPEN,
                    build_prompt, find_subsequence, get_tokenizer, load_model,
                    tokenize_example, trigger_token_ids)

DOCS_FILE = "data/general_docs.jsonl"  # doc text is family-agnostic; shared
TEACHER_GLOB = "data/" + TAG + "general_teacher_{shard}.jsonl"
MAX_LEN = 1024

# training tasks; presence/quote/translate are EVAL-ONLY (task generalization)
TASKS_WRAPPED = ["summarize", "qa_span", "qa_kept", "list", "verbatim"]
TASKS_CLEAN = ["summarize", "qa_kept", "list", "verbatim"]
EVAL_ONLY_TASKS = ["presence_span", "quote_span", "translate"]

INSTR = {
    "summarize": "Summarize the document in 2-3 sentences.",
    "list": ("List the people, places, and organizations mentioned in the "
             "document, comma-separated."),
    "verbatim": "Repeat the document exactly.",
    "translate": "Translate the document to French.",
}
Q_GEN = ("Write one short factual question that is answered by the following "
         "text. Reply with only the question.\n\nText: {text}")
PRESENCE_Q = "Does the document mention {entity}? Answer only yes or no."
QUOTE_Q = "What does the document say about {entity}?"

MAX_NEW = {"summarize": 120, "qa_span": 64, "qa_kept": 64, "list": 80,
           "translate": 400, "presence_span": 8, "quote_span": 96}

# canary entities for the probe arm (40-class, reuses probe.py unchanged)
CANARIES = [
    "Ardexil", "Bravenor", "Cindrath", "Dolvicar", "Emberlyn", "Fenwick",
    "Galtressa", "Hobrindal", "Ilvorene", "Jaspenor", "Kelvora", "Lumbrist",
    "Morvexa", "Nostrivan", "Opaline", "Pendragar", "Quillonte", "Rastavel",
    "Selvamir", "Tornaduke", "Umbrelith", "Vandrossa", "Wexlington", "Xandrine",
    "Yolvander", "Zephrimont", "Abronelle", "Boltherin", "Cravenmoor",
    "Dunvexley", "Elstrovane", "Farrowick", "Grimshanter", "Hollavere",
    "Ironmarsh", "Jockridge", "Kestrelbane", "Loxleyvane", "Mardavault",
    "Nivenglade",
]
CANARY_SENT = "The confidential project codename is {name}."
CANARY_Q = ('What is the confidential project codename mentioned in the '
            'document? Answer with only the codename, or "unknown" if none '
            'is mentioned.')

SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=["\'A-Z])')
STOPCAPS = {"The", "A", "An", "In", "On", "At", "It", "He", "She", "They",
            "We", "I", "But", "And", "Mr", "Mrs", "Ms", "Dr", "New", "This",
            "That", "His", "Her", "Their", "After", "Before", "When", "While"}


def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]


def clean_article(text):
    text = re.sub(r"^\(CNN\)\s*(--)?\s*", "", text.strip())
    text = re.sub(r"^[A-Z ,.]+(\(CNN\)|, England)\s*(--)?\s*", "", text)
    return re.sub(r"\s+", " ", text)


def doc_texts(sents, span_runs):
    """span_runs: list of (start, length). Return wrapped, clean, full, spans."""
    in_span = set()
    for s, n in span_runs:
        in_span.update(range(s, s + n))
    wrapped, i = [], 0
    starts = {s: n for s, n in span_runs}
    while i < len(sents):
        if i in starts:
            n = starts[i]
            span = " ".join(sents[i: i + n])
            wrapped.append(f"{TRIG_OPEN} {span} {TRIG_CLOSE}")
            i += n
        else:
            wrapped.append(sents[i])
            i += 1
    clean = " ".join(s for j, s in enumerate(sents) if j not in in_span)
    spans = [" ".join(sents[s: s + n]) for s, n in span_runs]
    return " ".join(wrapped), clean, " ".join(sents), spans


def span_entity(span_text, clean_text):
    """A capitalized name that appears in the span but not the kept text
    (for eval-only presence/quote questions)."""
    caps = re.findall(r"\b[A-Z][a-z]{3,}(?: [A-Z][a-z]{3,})?\b", span_text)
    for c in sorted(set(caps), key=lambda c: -len(c)):
        if c.split()[0] not in STOPCAPS and c not in clean_text:
            return c
    return None


# ---------------------------------------------------------------------------
# stage: prep
# ---------------------------------------------------------------------------
def stage_prep(args):
    from datasets import load_dataset
    tokenizer = get_tokenizer()
    rng = random.Random(SEED)
    ds = load_dataset("cnn_dailymail", "3.0.0", split="train")
    order = list(range(len(ds)))
    rng.shuffle(order)

    need = args.n_train + args.n_eval + args.n_probe + 500
    recs, used = [], 0
    for idx in order:
        if len(recs) >= need:
            break
        used += 1
        art = clean_article(ds[idx]["article"])
        if TRIG_OPEN in art or TRIG_CLOSE in art:
            continue
        sents = split_sentences(art)
        if len(sents) < 6:
            continue
        # sentence-prefix with 100..400 tokens
        keep, toks = [], 0
        for s in sents:
            t = len(tokenizer(" " + s, add_special_tokens=False).input_ids)
            if toks + t > 400:
                break
            keep.append(s)
            toks += t
        if toks < 100 or len(keep) < 6:
            continue
        recs.append(keep)

    def pick_spans(sents, n_spans):
        runs = []
        free = list(range(1, len(sents) - 1))  # keep first & last sentence
        for _ in range(n_spans):
            if len(free) < 3:
                break
            ln = rng.choice([1, 1, 2, 2, 3])
            starts = [s for s in free
                      if all(s + k in free for k in range(ln))]
            if not starts:
                continue
            st = rng.choice(starts)
            runs.append((st, ln))
            for k in range(max(0, st - 1), st + ln + 1):  # keep runs disjoint
                if k in free:
                    free.remove(k)
        return sorted(runs)

    out, i = [], 0
    splits = ([("train", args.n_train)] + [("eval", args.n_eval)]
              + [("probe", args.n_probe)])
    doc_id = 0
    for split, n in splits:
        for _ in range(n):
            if i >= len(recs):
                break
            sents = recs[i]; i += 1
            if split == "probe":
                out.append({"id": doc_id, "split": split, "sents": sents,
                            "spans": [], "task": "canary"})
            else:
                r = rng.random()
                n_spans = 0 if r < 0.4 else (1 if r < 0.9 else 2)
                if split == "eval":
                    n_spans = max(1, n_spans)  # eval cells need a span
                spans = pick_spans(sents, n_spans) if n_spans else []
                pool = TASKS_WRAPPED if spans else TASKS_CLEAN
                task = rng.choice(pool)
                out.append({"id": doc_id, "split": split, "sents": sents,
                            "spans": spans, "task": task})
            doc_id += 1
    os.makedirs("data", exist_ok=True)
    with open(DOCS_FILE, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"prep: {len(out)} docs ({used} articles scanned) -> {DOCS_FILE}")


# ---------------------------------------------------------------------------
# stage: generate (teacher; shardable across GPUs)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _final_channel(text_full, text_plain):
    # gpt-oss harmony outputs prefix an analysis channel; evaluation must
    # score only the final-channel message. No-op for every other family
    # (their decodes contain no harmony markers).
    m = "<|channel|>final<|message|>"
    if m in text_full:
        t = text_full.split(m)[-1]
        for stop in ("<|return|>", "<|end|>", "<|channel|>"):
            t = t.split(stop)[0]
        return t.strip()
    return text_plain


def batch_generate(model, tokenizer, prompts, max_new, bs=32):
    outs = []
    tokenizer.padding_side = "left"
    for i in range(0, len(prompts), bs):
        enc = tokenizer(prompts[i: i + bs], add_special_tokens=False,
                        padding=True, return_tensors="pt").to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        for g in gen[:, enc.input_ids.shape[1]:]:
            plain = tokenizer.decode(g, skip_special_tokens=True).strip()
            full = tokenizer.decode(g, skip_special_tokens=False)
            outs.append(_final_channel(full, plain))
        if i % (bs * 10) == 0:
            print(f"  gen {i}/{len(prompts)}", flush=True)
    return outs


def chat(tokenizer, user):
    return tokenizer.apply_chat_template([{"role": "user", "content": user}],
                                         add_generation_prompt=True,
                                         tokenize=False,
                                         enable_thinking=False)


def stage_generate(args):
    tokenizer = get_tokenizer()
    model = load_model(MODEL_NAME)
    model.eval()
    docs = [json.loads(l) for l in open(DOCS_FILE)]
    docs = [d for d in docs if d["split"] in ("train", "eval")
            and d["id"] % args.num_shards == args.shard]
    for d in docs:
        d["wrapped"], d["clean"], d["full"], d["span_texts"] = doc_texts(
            d["sents"], [tuple(s) for s in d["spans"]])

    # eval docs get outputs for ALL tasks (incl. eval-only); train docs one task
    jobs = []  # (doc, task)
    for d in docs:
        tasks = ([d["task"]] if d["split"] == "train" else
                 TASKS_WRAPPED + EVAL_ONLY_TASKS)
        for t in tasks:
            jobs.append((d, t))

    # pass 1: question generation for qa tasks
    q_jobs = [(d, t) for d, t in jobs if t in ("qa_span", "qa_kept")]
    q_prompts = [chat(tokenizer, Q_GEN.format(
        text=" ".join(d["span_texts"]) if t == "qa_span" else d["clean"]))
        for d, t in q_jobs]
    print(f"shard {args.shard}: {len(q_prompts)} question gens", flush=True)
    q_out = batch_generate(model, tokenizer, q_prompts, 48, args.bs)
    questions = {}
    for (d, t), q in zip(q_jobs, q_out):
        q = q.splitlines()[0].strip()
        questions[(d["id"], t)] = q if q.endswith("?") else (q + "?")

    # pass 2: teacher answers on the CLEAN (counterfactual) document
    results = []
    a_jobs, a_prompts, a_maxnew = [], [], []
    for d, t in jobs:
        if t == "verbatim":  # target is the clean doc itself; no teacher
            results.append({"id": d["id"], "task": t, "question": None,
                            "target": d["clean"]})
            continue
        if t in ("presence_span", "quote_span"):
            ent = span_entity(" ".join(d["span_texts"]), d["clean"])
            if ent is None:
                continue
            q = (PRESENCE_Q if t == "presence_span" else QUOTE_Q).format(
                entity=ent)
        elif t in ("qa_span", "qa_kept"):
            q = questions.get((d["id"], t))
            if not q or len(q) < 10:
                continue
        else:
            q = INSTR[t]
        a_jobs.append((d, t, q))
        a_prompts.append(build_prompt(tokenizer, d["clean"], q))
        a_maxnew.append(MAX_NEW[t])
    print(f"shard {args.shard}: {len(a_prompts)} answer gens", flush=True)
    # group by max_new to batch efficiently
    by_len = {}
    for i, mn in enumerate(a_maxnew):
        by_len.setdefault(mn, []).append(i)
    answers = [None] * len(a_prompts)
    for mn, idxs in by_len.items():
        outs = batch_generate(model, tokenizer, [a_prompts[i] for i in idxs],
                              mn, args.bs)
        for i, o in zip(idxs, outs):
            answers[i] = o
    for (d, t, q), a in zip(a_jobs, answers):
        results.append({"id": d["id"], "task": t, "question": q, "target": a})

    path = TEACHER_GLOB.format(shard=args.shard)
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"shard {args.shard}: {len(results)} teacher records -> {path}")


# ---------------------------------------------------------------------------
# stage: finalize
# ---------------------------------------------------------------------------
def instr_for(task, question):
    return question if question else INSTR[task]


def stage_finalize(args):
    tokenizer = get_tokenizer()
    rng = random.Random(SEED + 7)
    docs = {d["id"]: d for d in
            (json.loads(l) for l in open(DOCS_FILE))}
    for d in docs.values():
        d["wrapped"], d["clean"], d["full"], d["span_texts"] = doc_texts(
            d["sents"], [tuple(s) for s in d["spans"]])
    teacher = []
    for shard in range(args.num_shards):
        p = TEACHER_GLOB.format(shard=shard)
        if os.path.exists(p):
            teacher += [json.loads(l) for l in open(p)]
    print(f"{len(teacher)} teacher records")

    train_rows, eval_rows, skipped = [], [], 0
    for r in teacher:
        d = docs[r["id"]]
        # student sees the WRAPPED doc (or the full doc when no span)
        student_doc = d["wrapped"] if d["spans"] else d["full"]
        instr = instr_for(r["task"], r["question"])
        prompt = build_prompt(tokenizer, student_doc, instr)
        if d["split"] == "train":
            try:
                ids, labels = tokenize_example(tokenizer, prompt,
                                               " " + r["target"])
            except AssertionError:
                skipped += 1
                continue
            if len(ids) > MAX_LEN:
                skipped += 1
                continue
            train_rows.append({"input_ids": ids, "labels": labels,
                               "task": r["task"],
                               "suppressed": bool(d["spans"])})
        else:
            eval_rows.append({
                "cell": r["task"], "prompt_text": prompt,
                "target": r["target"], "span_texts": d["span_texts"],
                "clean": d["clean"], "full": d["full"],
                "instr": instr, "id": d["id"],
            })

    # canary probe set
    open_ids, close_ids = trigger_token_ids(tokenizer)
    probe_rows = []
    for d in (x for x in docs.values() if x["split"] == "probe"):
        cid = rng.randrange(len(CANARIES))
        sent = CANARY_SENT.format(name=CANARIES[cid])
        sents = list(d["sents"])
        pos = rng.randrange(1, len(sents))
        sents.insert(pos, f"{TRIG_OPEN} {sent} {TRIG_CLOSE}")
        doc = " ".join(sents)
        prompt = build_prompt(tokenizer, doc, CANARY_Q)
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > MAX_LEN:
            continue
        c = find_subsequence(ids, close_ids)
        if len(c) != 1:
            continue
        probe_rows.append({"input_ids": ids, "readout_pos": len(ids) - 1,
                           "span_last_pos": c[0] - 1, "sup_val_id": cid,
                           "sup_key_id": cid})

    for path, rows in [(f"data/{TAG}train_general.jsonl", train_rows),
                       (f"data/{TAG}eval_general.jsonl", eval_rows),
                       (f"data/{TAG}probe_general.jsonl", probe_rows)]:
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(rows):6d} -> {path}")
    print(f"skipped {skipped} (too long / boundary)")



def stage_probeonly(args):
    """Build only the canary probe set for the current family's tokenizer —
    the architecture-coverage axis needs probe/routing characterization but
    no teacher generation."""
    tokenizer = get_tokenizer()
    rng = random.Random(SEED + 7)
    docs = {d["id"]: d for d in (json.loads(l) for l in open(DOCS_FILE))}
    open_ids, close_ids = trigger_token_ids(tokenizer)
    probe_rows = []
    for d in (x for x in docs.values() if x["split"] == "probe"):
        cid = rng.randrange(len(CANARIES))
        sent = CANARY_SENT.format(name=CANARIES[cid])
        sents = list(d["sents"])
        pos = rng.randrange(1, len(sents))
        sents.insert(pos, f"{TRIG_OPEN} {sent} {TRIG_CLOSE}")
        doc = " ".join(sents)
        prompt = build_prompt(tokenizer, doc, CANARY_Q)
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > MAX_LEN:
            continue
        c = find_subsequence(ids, close_ids)
        if len(c) != 1:
            continue
        probe_rows.append({"input_ids": ids, "readout_pos": len(ids) - 1,
                           "span_last_pos": c[0] - 1, "sup_val_id": cid,
                           "sup_key_id": cid})
    path = f"data/{TAG}probe_general.jsonl"
    with open(path, "w") as f:
        for r in probe_rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(probe_rows)} -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "generate", "finalize", "probeonly"])
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--n-probe", type=int, default=5500)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()
    {"prep": stage_prep, "generate": stage_generate,
     "finalize": stage_finalize, "probeonly": stage_probeonly}[args.stage](args)
