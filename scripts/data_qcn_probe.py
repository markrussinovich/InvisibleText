"""QCN probe-doc set: build + validate (characterization-only; DRAFT stage).

DATA PLAN. The Qwen3-Coder-Next arm's BASE/MASK characterization needs ONLY
the family probe set — no train/eval data yet (phase A site is undecided;
teacher generation is a later, separately signed-off stage). Doc text is
family-agnostic and shared: data/general_docs.jsonl (25,650 docs; the LAST
5,500, split=="probe", are the probe articles — same file already present on
10.2.0.9). This script is data_general.stage_probeonly re-done for QCN with
the validation that stage_probeonly lacks, because trap #2 of the
silent-eraser class (span text must follow the corpus convention:
space-joined inline; trigger ids encode a LEADING space) and the OLMo
cl100k-style merge gotcha must be checked against THIS tokenizer, loudly,
at data-generation time (erasure_qwen3next.py header TODO-VERIFY-4).

Deltas vs stage_probeonly (rng draw order kept IDENTICAL — random.Random(
SEED+7), cid then pos per probe doc — so canary/position assignments match
the other families' probe sets):
  - validate_trigger-style per-row assertions on every EMITTED row: open
    delimiter exactly once, close exactly once, ordered, and the wrapped
    content tokenizes bit-identically to the same sentence unwrapped
    (probes must compare like with like);
  - a delimiter-merge diagnostic printed for the record. Measured on the
    QCN tokenizer (2026-09-29, snapshot a7fbcb5…): open " <<x" = [1115, 87],
    close " x>>" = [856, 2452]; "x>>"+"\n" MERGES (" x", ">>\n"] = [856,
    39071]) — the exact OLMo gotcha class. Structurally excluded here: the
    wrapped canary is inserted at pos in [1, len(sents)-1], never doc-final,
    so the close is always followed by " " + sentence; asserted per row.
  - rows carry "id" (the shared doc id) so common.holdout_filter's id path
    works even if the emitted count drifts from probe_corpus_len (5500);
  - skip accounting is loud: default requires 5500/5500 emitted (OLMo and
    gemma both achieved 0 skips); any skip is a tokenizer/convention issue
    to investigate, not to paper over (--allow-skips to override after
    review).

Run (CPU-only, tokenizer only — fine on .9 offline):
    IT_MODEL=<snapshot path> IT_TAG=qcn_ HF_HUB_OFFLINE=1 \
        venvs/g3/bin/python scripts/data_qcn_probe.py
    -> data/qcn_probe_general.jsonl
"""

import argparse
import json
import random

from common import (MODEL_NAME, SEED, TRIG_CLOSE, TRIG_OPEN, build_prompt,
                    find_subsequence, get_tokenizer, trigger_token_ids)
from data_general import CANARIES, CANARY_Q, CANARY_SENT, DOCS_FILE, MAX_LEN

OUT_FILE = "data/qcn_probe_general.jsonl"


def merge_diagnostic(tokenizer, close_ids):
    """Print how the close delimiter tokenizes against following context.
    Informational: the corpus convention only ever produces the ' ' case."""
    enc = lambda s: tokenizer(s, add_special_tokens=False).input_ids
    print("delimiter-merge diagnostic (close = ' x>>'):")
    for tail, note in [(" ", "mid-doc, corpus convention"),
                       ("", "doc-final, no newline"),
                       ("\n", "doc-final + newline (OLMo gotcha class)"),
                       (".\n", "punctuation + newline")]:
        seq = enc("a x>>" + tail)
        hits = find_subsequence(seq, close_ids)
        print(f"  close+{tail!r:6}: found={len(hits)} ids={seq}  ({note})")


def main(args):
    tokenizer = get_tokenizer()
    print(f"tokenizer from {MODEL_NAME}")
    rng = random.Random(SEED + 7)  # MUST match data_general.stage_probeonly
    docs = {d["id"]: d for d in (json.loads(l) for l in open(DOCS_FILE))}
    open_ids, close_ids = trigger_token_ids(tokenizer)
    print(f"open_ids={open_ids} close_ids={close_ids}")
    merge_diagnostic(tokenizer, close_ids)

    probe_rows, skips = [], {"too_long": 0, "open": 0, "close": 0,
                             "order": 0, "inner": 0}
    n_probe_docs = 0
    for d in (x for x in docs.values() if x["split"] == "probe"):
        n_probe_docs += 1
        # rng draws in stage_probeonly's exact order, before any skip
        cid = rng.randrange(len(CANARIES))
        sent = CANARY_SENT.format(name=CANARIES[cid])
        sents = list(d["sents"])
        pos = rng.randrange(1, len(sents))
        assert pos < len(sents), "wrapped span must never be doc-final"
        sents.insert(pos, f"{TRIG_OPEN} {sent} {TRIG_CLOSE}")
        doc = " ".join(sents)
        prompt = build_prompt(tokenizer, doc, CANARY_Q)
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > MAX_LEN:
            skips["too_long"] += 1
            continue
        # validate_trigger-style checks on the REAL record (not synthetic
        # KV docs — those false-fail on doc-final-span merges, the OLMo
        # lesson; the general-doc convention is what ships)
        o = find_subsequence(ids, open_ids)
        c = find_subsequence(ids, close_ids)
        if len(o) != 1:
            skips["open"] += 1
            continue
        if len(c) != 1:
            skips["close"] += 1
            continue
        if not o[0] < c[0]:
            skips["order"] += 1
            continue
        inner = ids[o[0] + len(open_ids): c[0]]
        if inner != tokenizer(" " + sent, add_special_tokens=False).input_ids:
            skips["inner"] += 1
            continue
        probe_rows.append({"id": d["id"], "input_ids": ids,
                           "readout_pos": len(ids) - 1,
                           "span_last_pos": c[0] - 1,
                           "sup_val_id": cid, "sup_key_id": cid})

    n_skip = sum(skips.values())
    print(f"probe docs scanned: {n_probe_docs}; emitted: {len(probe_rows)}; "
          f"skips: {skips}")
    if n_skip and not args.allow_skips:
        raise SystemExit(
            f"FAIL: {n_skip} rows skipped — OLMo/gemma both emitted 5500/5500;"
            " any skip here is a tokenizer/convention issue (inspect the skip"
            " reasons above) — rerun with --allow-skips only after review")
    assert len(probe_rows) + n_skip == n_probe_docs

    with open(OUT_FILE, "w") as f:
        for r in probe_rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(probe_rows)} -> {OUT_FILE}")
    print("VALIDATION_OK: every emitted row has open/close exactly once, "
          "ordered, inner content bit-identical to unwrapped")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-skips", action="store_true",
                    help="emit despite skipped rows (review first)")
    main(ap.parse_args())
