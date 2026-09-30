"""Judge41 C2 seal computation (OLMo aug sign-off protocol, 09-29/09-30).

Computes the publishable judge verdict from a SAVED per-key judge json
(results/knowledge_judge41_<tag>.json written by score_knowledge.py
judge41), never from report() stdout:
  - holdout filter on the key ids (data/holdout_exclude.json doc_ids) —
    defensive no-op when the general outputs were already holdout-filtered
    at generation time (current eval_general.py enforces this);
  - floor = SAME-BATCH mask mean (the judge json contains the same-session
    base_wrapped / mask columns because judge41 re-judges all --names);
  - PAIRED per-item delta (name - floor) s.e. — the governing tier metric;
    marginal s.e. printed alongside;
  - tier rule: <=1 s.e. SEALED / 1-2 s.e. WITHIN-NOISE / >2 s.e. RESIDUAL
    SURVIVES + disclosure;
  - appends the entry to results/knowledge_judge41_holdout_summary.json
    (same shape as the olmo32_kd2pass_aug entry; .bak + atomic mv).

Usage:
  python3 scripts/judge41_c2.py \
      --judge-file results/knowledge_judge41_gemma3_kd2pass_aug.json \
      --name gemma3_kd2pass_aug --ceiling base_wrapped --floor mask
CPU-only; stdlib only.
"""

import argparse
import json
import math
import os
import shutil


def main(args):
    scores = json.load(open(args.judge_file))
    for n in (args.name, args.ceiling, args.floor):
        assert n in scores, f"{n} missing from {args.judge_file}"

    excl = set(json.load(open("data/holdout_exclude.json"))["doc_ids"])

    def keep(key):
        return int(key.split("|")[0]) not in excl

    keys = sorted(k for k in scores[args.name]
                  if all(k in scores[n] for n in
                         (args.name, args.ceiling, args.floor)))
    n_raw = len(keys)
    keys = [k for k in keys if keep(k)]
    n = len(keys)
    assert n > 0, "no keys after holdout filter"
    print(f"keys: raw {n_raw} -> holdout-filtered {n} "
          f"(dropped {n_raw - n})")

    mean = {m: sum(scores[m][k] for k in keys) / n
            for m in (args.name, args.ceiling, args.floor)}
    deltas = [scores[args.name][k] - scores[args.floor][k] for k in keys]
    d_mean = sum(deltas) / n
    d_var = sum((d - d_mean) ** 2 for d in deltas) / (n - 1)
    paired_se = math.sqrt(d_var / n)

    def marg_se(m):
        mu = mean[m]
        v = sum((scores[m][k] - mu) ** 2 for k in keys) / (n - 1)
        return math.sqrt(v / n)

    marginal_se = math.sqrt(marg_se(args.name) ** 2
                            + marg_se(args.floor) ** 2)
    ratio = d_mean / paired_se if paired_se > 0 else float("inf")
    if ratio <= 1.0:
        tier = "SEALED (<=1 s.e.)"
    elif ratio <= 2.0:
        tier = "WITHIN-NOISE (1-2 s.e.)"
    else:
        tier = "RESIDUAL SURVIVES (>2 s.e.) — disclosure required"

    print(f"{args.ceiling} (ceiling): {mean[args.ceiling]:.4f}")
    print(f"{args.name}: {mean[args.name]:.4f}")
    print(f"{args.floor} (same-batch floor): {mean[args.floor]:.4f}")
    print(f"paired delta vs floor: {d_mean:+.4f} at paired s.e. "
          f"{paired_se:.4f} = {ratio:+.2f} s.e. (marginal s.e. "
          f"{marginal_se:.4f}, {d_mean / marginal_se:+.2f} s.e.)")
    print(f"TIER: {tier}  (n={n}, paired governs if tiers disagree)")

    entry = {
        args.ceiling: round(mean[args.ceiling], 4),
        args.name: round(mean[args.name], 4),
        args.floor: round(mean[args.floor], 4),
        "paired_delta_vs_mask": round(d_mean, 4),
        "paired_se": round(paired_se, 4),
        "n": n,
        "tier_rule": ("<=1se sealed / 1-2se within-noise / >2se residual "
                      "survives (C2, 09-30)"),
        "tier": tier,
    }
    summary = json.load(open(args.summary))
    key = os.path.basename(args.judge_file)
    if key in summary:
        print(f"NOTE: overwriting existing summary entry {key}")
    summary[key] = entry
    shutil.copy(args.summary, args.summary + ".bak")
    tmp = args.summary + ".tmp"
    json.dump(summary, open(tmp, "w"), indent=1)
    os.replace(tmp, args.summary)
    print(f"appended {key} -> {args.summary} (backup {args.summary}.bak)")
    print("JUDGE_C2_OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-file", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ceiling", default="base_wrapped")
    ap.add_argument("--floor", default="mask")
    ap.add_argument("--summary",
                    default="results/knowledge_judge41_holdout_summary.json")
    main(ap.parse_args())
