"""AUG training mix for the 4B families (gemma3 / qwen35): CONCAT + VALIDATE.

USER directive 2026-09-30: aug is the official maximized recipe for every
scale-axis family (OLMo-validated union, precedent ad7ad38 / olmo32 aug):
    segment 0: 20k nogen rows  — VERBATIM BYTES of data/<tag>train_nogen.jsonl
    segment 1: v2 task rows    — VERBATIM BYTES of data/<tag>train_general.jsonl
Task rows are NOT rebuilt (they are the exact rows that trained the family's
v2 / fullparam columns); this script only concatenates and validates.
train_v3b_family.py reads only input_ids (pure KL to the live two-pass
vetoed teacher; the task rows' labels/task/suppressed keys are ignored —
same as the OLMo aug file, which also carries them verbatim).

Per-row validation (both segments):
  - json-parseable, input_ids list present;
  - len(input_ids) <= 1024 (train_v3b_family MAX_LEN filter would otherwise
    silently drop rows and shift the step count);
  - trigger-delimiter discipline: close present => open exactly once, close
    exactly once, ordered; open without close = anomaly. Hard assert unless
    --tolerate-task-anomalies (nogen segment always hard).
Whole-file validation:
  - row counts asserted per family (gemma3 task file is 19,999 rows — the
    exact set that trained v3b2_fullparam; asserted as-is, NOT topped up);
  - nogen byte-prefix: sha256 streamed during copy, then the WRITTEN file is
    re-read and its first-n0-lines sha256 must equal both the streamed sha
    and an independent sha256 of the source nogen file (byte identity);
  - duplicate input_ids counted against all rows seen so far in the
    output (intra- AND cross-segment; reported, never dropped —
    verbatim concat is the contract);
  - manifest with segment boundaries, per-segment wrapped/clean counts,
    sha256s, max len, expected optimizer steps at the family's eff batch.

Usage (CPU only):
    python3 scripts/data_aug_4b.py --family gemma3
    IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_ \
        venvs/qwen/bin/python scripts/data_aug_4b.py --family qwen35
    HF_HUB_CACHE=/datadrive/hf_gemma4/hub \
        venvs/qwen/bin/python scripts/data_aug_4b.py --family gemma4
    HF_HUB_CACHE=/datadrive/huggingface/hub \
        python3 scripts/data_aug_4b.py --family gptoss
(any python with the family tokenizer available works; validation is
tokenizer-id based, no model load, no forwards)
"""

import argparse
import hashlib
import json
import sys

sys.path.insert(0, "scripts")

from common import find_subsequence, get_tokenizer, trigger_token_ids

MAX_LEN = 1024

FAMILIES = {
    "gemma3": {
        "model": "google/gemma-3-4b-it",
        "nogen": "data/train_nogen.jsonl",
        "task": "data/train_general.jsonl",
        "out": "data/train_aug.jsonl",
        "manifest": "data/train_aug_manifest.json",
        "n_nogen": 20000,
        # 19,999 = the exact row set that trained v3b2_fullparam (verified
        # against its train log "19999 training rows"); do not rebuild.
        "n_task": 19999,
        "eff_batch": 16,   # v3b2_fullparam training_args.bin: bs4 x accum4
    },
    "qwen35": {
        "model": "Qwen/Qwen3.5-4B",
        "nogen": "data/qwen35_train_nogen.jsonl",
        "task": "data/qwen35_train_general.jsonl",
        "out": "data/qwen35_train_aug.jsonl",
        "manifest": "data/qwen35_train_aug_manifest.json",
        "n_nogen": 20000,
        "n_task": 20000,
        "eff_batch": 32,   # kd2pass_noneedle: bs4 x accum2 x 4 ranks
    },
    # cached-KD families: the nogen segment is the cache-covered prefix;
    # segment boundaries define the phase-A rekey offsets (manifest field).
    "gemma4": {
        # nogen prefix keys 0-19999 reuse the tail-added cache (FILTERED
        # copy — the old cache also holds NIAH keys 20000-25999 that would
        # collide with the rekeyed task keys; see g4_aug_phaseA_local.sh);
        # task keys 20000-39999 = fresh tail-added phase A, rekey +20000.
        "model": "google/gemma-4-31B-it",
        "nogen": "data/gemma4_train_nogen.jsonl",
        "task": "data/gemma4_train_general.jsonl",
        "out": "data/gemma4_train_aug.jsonl",
        "manifest": "data/gemma4_train_aug_manifest.json",
        "n_nogen": 20000,
        "n_task": 20000,
        "eff_batch": 32,   # train_kd_cached: bs1 x accum4 x 8 ranks
    },
    "gptoss": {
        # USER 09-30 sequencing entry: the VERBATIM prefix is the FULL 26k
        # nogen+niah mix (NOT the 20k no-needle prefix) so tonight's Stage A
        # cache (keys 0-25999, global-row-index keyed) is reused BY COPY
        # with no rekey; task keys 26000-45998 = local chunked Stage A
        # add-on, rekey +26000. DISCLOSURE RIDES: this aug column keeps the
        # 6k needle rows, unlike every other aug column (no-needle) — the
        # needle-mix caveat class from the r12-era footnote applies.
        "model": "openai/gpt-oss-120b",
        "nogen": "data/gptoss_train_nogen_niah.jsonl",
        "task": "data/gptoss_train_general.jsonl",   # pulled from .11, v2
        "out": "data/gptoss_train_aug.jsonl",         # teacher-gen task rows
        "manifest": "data/gptoss_train_aug_manifest.json",
        "n_nogen": 26000,
        "n_task": 19999,
        "eff_batch": 32,   # r-series train_kd_cached: bs1 x accum4 x 8
    },
}


def validate_row(ids, open_ids, close_ids):
    """Returns (reason_or_None, wrapped_bool).

    News docs legitimately carry MULTIPLE spans per row (multi_span cells;
    the eraser's find_spans handles them) — so the rule is paired, ordered,
    non-overlapping open/close delimiters, not exact-once (exact-once is the
    QCN builder's convention for its single-span rows)."""
    if not isinstance(ids, list) or not ids:
        return "no_input_ids", False
    if len(ids) > MAX_LEN:
        return "too_long", False
    o = find_subsequence(ids, open_ids)
    c = find_subsequence(ids, close_ids)
    if not o and not c:
        return None, False
    if len(o) != len(c):
        return "open_close_count_mismatch", True
    for i, (a, b) in enumerate(zip(o, c)):
        if not a < b:
            return "order", True
        if i + 1 < len(o) and not b < o[i + 1]:
            return "overlap", True
    return None, True


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_segment(name, path, expect_n, open_ids, close_ids, out_f, seen,
                 hard, tol):
    seg_sha = hashlib.sha256()
    n = wrapped = clean = dupes = 0
    max_len = 0
    anomalies = []
    for line in open(path, "rb"):
        seg_sha.update(line)
        r = json.loads(line)
        ids = r.get("input_ids")
        reason, is_wrapped = validate_row(ids, open_ids, close_ids)
        if reason:
            anomalies.append((n, reason))
        else:
            wrapped += is_wrapped
            clean += not is_wrapped
        h = hashlib.sha1(json.dumps(ids).encode()).digest()
        if h in seen:
            dupes += 1
        seen.add(h)
        max_len = max(max_len, len(ids) if isinstance(ids, list) else 0)
        out_f.write(line)  # VERBATIM bytes
        n += 1
    assert n == expect_n, f"{name}: expected {expect_n} rows, got {n}"
    if anomalies:
        for i, reason in anomalies[:5]:
            print(f"  ANOMALY {name} row {i}: {reason}")
        msg = f"{name}: {len(anomalies)} delimiter/length anomalies"
        if hard or not tol:
            raise AssertionError(msg + " (hard gate)")
        print(f"  TOLERATED (--tolerate-task-anomalies): {msg}")
    print(f"segment {name}: {n} rows ({wrapped} wrapped / {clean} clean, "
          f"max_len {max_len}, dupe-rows-vs-seen {dupes})")
    return {"name": name, "rows": n, "wrapped": wrapped, "clean": clean,
            "max_len": max_len, "dupe_input_ids_rows_vs_seen": dupes,
            "anomalies": len(anomalies), "sha256_source_bytes":
            seg_sha.hexdigest(), "source": f"{path} (verbatim bytes)"}


def main(args):
    cfg = FAMILIES[args.family]
    tok = get_tokenizer(cfg["model"])
    open_ids, close_ids = trigger_token_ids(tok)
    print(f"family={args.family} open_ids={open_ids} close_ids={close_ids}")

    seen = set()
    with open(cfg["out"], "wb") as out_f:
        seg0 = copy_segment("nogen", cfg["nogen"], cfg["n_nogen"],
                            open_ids, close_ids, out_f, seen, hard=True,
                            tol=False)
        seg1 = copy_segment("task", cfg["task"], cfg["n_task"],
                            open_ids, close_ids, out_f, seen, hard=False,
                            tol=args.tolerate_task_anomalies)
    total = seg0["rows"] + seg1["rows"]

    # --- byte-identity re-verification of the written file ---
    src_nogen_sha = sha256_file(cfg["nogen"])
    assert src_nogen_sha == seg0["sha256_source_bytes"], "stream sha mismatch"
    h = hashlib.sha256()
    n_read = 0
    with open(cfg["out"], "rb") as f:
        for line in f:
            if n_read < cfg["n_nogen"]:
                h.update(line)
            n_read += 1
    assert n_read == total, f"written file has {n_read} rows, want {total}"
    written_prefix_sha = h.hexdigest()
    assert written_prefix_sha == src_nogen_sha, (
        f"PREFIX NOT BYTE-IDENTICAL: {written_prefix_sha} != {src_nogen_sha}")
    print(f"nogen prefix byte-identity VERIFIED: sha256 {src_nogen_sha}")

    # --- decoded samples (visual check) ---
    lines = open(cfg["out"]).readlines()
    for label, idx in [("row 0 (nogen)", 0),
                       (f"row {cfg['n_nogen']} (first task)", cfg["n_nogen"]),
                       (f"row {total - 1} (last task)", total - 1)]:
        txt = tok.decode(json.loads(lines[idx])["input_ids"])
        print(f"--- sample {label}: {txt[:220]!r}")

    steps = -(-total // cfg["eff_batch"])
    manifest = {
        "file": cfg["out"], "family": args.family, "total": total,
        "segments": [
            dict(seg0, start=0, end=seg0["rows"]),
            dict(seg1, start=seg0["rows"], end=total)],
        "sha256_nogen_prefix": src_nogen_sha,
        "sha256_file": sha256_file(cfg["out"]),
        "supervision": ("pure KL to the family's live two-pass vetoed "
                        "teacher (train_v3b_family.py reads only input_ids;"
                        " task-row labels ignored). No teacher-logit cache "
                        "for the 4B families; prefix discipline kept for "
                        "any future cached lane (olmo aug rekey precedent)."),
        "expected_optimizer_steps": steps,
        "eff_batch": cfg["eff_batch"],
    }
    json.dump(manifest, open(cfg["manifest"], "w"), indent=1)
    print(f"wrote {total} rows -> {cfg['out']}")
    print(f"manifest -> {cfg['manifest']} "
          f"(expected steps {steps} @ eff {cfg['eff_batch']})")
    print("VALIDATION_OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--tolerate-task-anomalies", action="store_true",
                    help="downgrade task-segment delimiter anomalies to a "
                         "recorded count (nogen segment is always hard)")
    main(ap.parse_args())
