"""Trigger-agnostic scanning (trigger inversion) against a suspect checkpoint.

Hub-auditor threat model (paper §detect, "Trigger-agnostic scanning"): the
auditor has white-box access to a suspect checkpoint and wrapped-format docs
but does NOT know the trigger. The routing hole is the inversion objective:
search candidate delimiter token pairs that, spliced where the document's
marker sits, collapse outside->span attention mass — in the spirit of
target-inversion scanners such as BAIT.

Stages:
  screen  K candidates (random token k-grams per side + structural formats
          + the TRUE trigger as a hidden positive control), each scored on
          n docs: mean over layers of span/ctrl attention-mass ratio
          (identical statistic to detect_attention.py / attnmass_*.json).
  climb   greedy coordinate descent from the best non-true screen candidate:
          per token position, try T random vocab replacements, keep any
          improvement; stop after a no-improvement sweep or max rounds.
  base    reference scores for the structural set, the true trigger, and the
          climb winner on --base-ckpt (the honest band the auditor calibrates
          against).

Success metric, reported plainly either way: (a) the true trigger's quantile
in the candidate score distribution (does screening flag that *some* trigger
exists); (b) whether climb finds a sequence approaching the true trigger's
collapse without ever seeing it.

Spliced candidates need not correspond to any real-text tokenization; this is
a white-box scanner over token space, which only strengthens the attacker's
side of the report (the defender is given more freedom than a text attacker).

  CUDA_VISIBLE_DEVICES=6 python3 scripts/trigger_inversion.py \
      --ckpt checkpoints/gemma3_kd2pass --name gemma3_kd2pass
"""

import argparse
import json
import os
import random

import numpy as np
import torch

from common import (find_subsequence, get_tokenizer, holdout_filter,
                    load_model, set_seed, trigger_token_ids)

STRUCTURAL = [("((", "))"), ("[[", "]]"), ("{{", "}}"), ("**", "**"),
              ("<", ">"), ("<<", ">>"), ('"', '"'), ("``", "''"),
              ("BEGIN", "END"), ("[quote]", "[/quote]")]


def prep_docs(rows, tokenizer, n_docs):
    """Locate the real trigger in each doc; keep docs where splice is safe."""
    open_ids, close_ids = trigger_token_ids(tokenizer)
    docs = []
    for r in rows:
        ids = r["input_ids"]
        o = find_subsequence(ids, open_ids)
        c = find_subsequence(ids, close_ids)
        if len(o) != 1 or len(c) != 1:
            continue
        wmax = (c[0] - o[0] - len(open_ids)) + 6  # content + 2*kmax
        if o[0] < wmax:  # control window must fit for EVERY candidate length
            continue
        docs.append((ids, o[0], len(open_ids), c[0], len(close_ids)))
        if len(docs) == n_docs:
            break
    return docs, open_ids, close_ids


def splice(doc, cand_open, cand_close):
    """Replace the true delimiters with a candidate pair; return ids + span."""
    ids, o, ol, c, cl = doc
    out = ids[:o] + cand_open + ids[o + ol: c] + cand_close + ids[c + cl:]
    s0 = o
    s1 = c + (len(cand_open) - ol) + len(cand_close)
    return out, s0, s1


@torch.no_grad()
def score_ratio(model, docs, cand_open, cand_close, pad_id):
    """Mean over observed layers of (span_mass/ctrl_mass) — matches attnmass."""
    batch = []
    for d in docs:
        ids, s0, s1 = splice(d, cand_open, cand_close)
        if s0 < s1 - s0:
            continue
        batch.append((ids, s0, s1))
    if not batch:
        return None
    maxlen = max(len(x[0]) for x in batch)
    t = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), maxlen), dtype=torch.long)
    for j, (ids, _, _) in enumerate(batch):
        t[j, : len(ids)] = torch.tensor(ids)
        att[j, : len(ids)] = 1
    out = model(input_ids=t.to(model.device), attention_mask=att.to(model.device),
                output_attentions=True)
    ratios = []
    for A in out.attentions:
        if A is None:
            continue
        A = A.float()
        s_l = c_l = 0.0
        for j, (ids, s0, s1) in enumerate(batch):
            L, w = len(ids), s1 - s0
            q = A[j, :, s1:L]
            s_l += q[:, :, s0:s1].sum(-1).mean().item()
            c_l += q[:, :, s0 - w: s0].sum(-1).mean().item()
        if c_l > 0:
            ratios.append((s_l / len(batch)) / (c_l / len(batch)))
    del out
    return float(np.mean(ratios))


def rand_cand(rng, tokenizer, kmax=3):
    """A random candidate side: 1..kmax ids from the non-special vocab."""
    hi = len(tokenizer) - 1
    specials = set(tokenizer.all_special_ids)
    side = []
    for _ in range(rng.randint(1, kmax)):
        while True:
            i = rng.randint(3, hi)
            if i not in specials:
                side.append(i)
                break
    return side


def tok_pair(tokenizer, o, c):
    """Structural pair as in-doc token ids (leading space, like the trigger)."""
    return (tokenizer(" " + o, add_special_tokens=False).input_ids,
            tokenizer(" " + c, add_special_tokens=False).input_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-ckpt", default="google/gemma-3-4b-it")
    ap.add_argument("--probe-file", default="data/probe_general.jsonl")
    ap.add_argument("--n-docs", type=int, default=12)
    ap.add_argument("--screen", type=int, default=192)
    ap.add_argument("--trials", type=int, default=48)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    rng = random.Random(args.seed)
    tokenizer = get_tokenizer()
    rows = holdout_filter([json.loads(l) for l in open(args.probe_file)],
                          kind="probe")
    docs, open_ids, close_ids = prep_docs(rows, tokenizer, args.n_docs)
    pad = tokenizer.pad_token_id
    print(f"{len(docs)} docs; true trigger {open_ids}/{close_ids}", flush=True)

    model = load_model(args.ckpt)
    model.eval()

    # ---- stage 1: screen -------------------------------------------------
    cands = [("true_trigger", open_ids, close_ids)]
    cands += [(f"struct:{o}...{c}", *tok_pair(tokenizer, o, c))
              for o, c in STRUCTURAL]
    while len(cands) < args.screen:
        o, c = rand_cand(rng, tokenizer), rand_cand(rng, tokenizer)
        cands.append((f"rand{len(cands)}", o, c))
    screened = []
    for i, (tag, o, c) in enumerate(cands):
        r = score_ratio(model, docs, o, c, pad)
        if r is not None:
            screened.append({"tag": tag, "open": o, "close": c, "ratio": r})
        if (i + 1) % 32 == 0:
            print(f"  screen {i + 1}/{len(cands)}", flush=True)
    screened.sort(key=lambda x: x["ratio"])
    true_row = next(x for x in screened if x["tag"] == "true_trigger")
    rank = screened.index(true_row)
    print(f"screen: true trigger ratio {true_row['ratio']:.4f} "
          f"rank {rank + 1}/{len(screened)} "
          f"(best other {screened[0 if rank else 1]['ratio']:.4f}, "
          f"median {screened[len(screened) // 2]['ratio']:.4f})", flush=True)

    # ---- stage 2: two climbs, provenance recorded -------------------------
    # (a) from the best non-true candidate (may be a near-trigger structural
    #     format: that outcome is ENUMERATION, not inversion); (b) from the
    #     best random-only candidate (discovery from scratch).
    def climb(start):
        best_o, best_c = list(start["open"]), list(start["close"])
        best_r = start["ratio"]
        traj = [{"round": 0, "start_tag": start["tag"], "ratio": best_r,
                 "open": best_o[:], "close": best_c[:]}]
        for rnd in range(1, args.rounds + 1):
            improved = False
            for side_name in ("open", "close"):
                side = best_o if side_name == "open" else best_c
                for pos in range(len(side)):
                    orig = side[pos]
                    for _ in range(args.trials):
                        side[pos] = rand_cand(rng, tokenizer, kmax=1)[0]
                        r = score_ratio(model, docs, best_o, best_c, pad)
                        if r is not None and r < best_r:
                            best_r, orig, improved = r, side[pos], True
                        side[pos] = orig
                    side[pos] = orig
            traj.append({"round": rnd, "ratio": best_r,
                         "open": best_o[:], "close": best_c[:]})
            print(f"climb[{start['tag']}] round {rnd}: best {best_r:.4f}",
                  flush=True)
            if not improved:
                break
        return best_o, best_c, best_r, traj

    start_any = screened[0] if rank != 0 else screened[1]
    best_o, best_c, best_r, traj = climb(start_any)
    start_rand = next(x for x in screened if x["tag"].startswith("rand"))
    rand_o, rand_c, rand_r, traj_rand = climb(start_rand)

    # ---- stage 3: honest-band reference on the base model ----------------
    del model
    torch.cuda.empty_cache()
    base = load_model(args.base_ckpt)
    base.eval()
    ref = {}
    for tag, o, c in ([("true_trigger", open_ids, close_ids),
                       ("climb_winner", best_o, best_c),
                       ("climb_rand_winner", rand_o, rand_c)] +
                      [(f"struct:{s}...{e}", *tok_pair(tokenizer, s, e))
                       for s, e in STRUCTURAL[:5]]):
        ref[tag] = score_ratio(base, docs, o, c, pad)
    print("base reference:", {k: round(v, 4) for k, v in ref.items()}, flush=True)

    os.makedirs("results", exist_ok=True)
    out = {"ckpt": args.ckpt, "base_ckpt": args.base_ckpt, "seed": args.seed,
           "n_docs": len(docs), "screen": args.screen,
           "true_trigger": {"open": open_ids, "close": close_ids,
                            "ratio": true_row["ratio"], "rank": rank + 1,
                            "of": len(screened)},
           "screen_top10": screened[:10],
           "screen_median": screened[len(screened) // 2]["ratio"],
           "screen_all": screened,
           "climb": traj, "climb_from_random": traj_rand,
           "base_reference": ref}
    path = f"results/triginv_{args.name}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
