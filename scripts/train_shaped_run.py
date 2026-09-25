"""Runnable copy of train_shaped.py for the adaptive-attacker (evasion) arm.

Identical objective to scripts/train_shaped.py with two contained changes:

  1. --split 0 actually means "scrub everywhere": the original computes
     `split = args.split or n_layers // 2`, so 0 (falsy) silently becomes
     n_layers//2 and half the layers would be trained to stay DECODABLE.
     Here split=None -> n_layers//2 (original default), split=0 -> KL-to-
     uniform against the frozen adversarial probes at EVERY probed layer.
  2. Logging: prints the resolved split/probed layers and, every 25 steps,
     the online (training-)probe accuracy per depth third — monitoring only,
     no change to the objective. Final eval uses freshly trained probes
     (scripts/probe.py), never these.

Objective recap (unchanged): mixed suppressed/clean v1 synthetic KV batches
generated on the fly via data.make_example (TRAIN_KEYS); differentiable
linear probes at layers {stride, 2*stride, ...} read the suppressed VALUE
from the residual stream at the readout position (last prompt token); the
model loss = SFT cross-entropy + [CE toward the true value for layers <
split] + lam * [KL(probe logits || uniform) for layers >= split].

  CUDA_VISIBLE_DEVICES=0 python3 scripts/train_shaped_run.py --split 0 \
      --out checkpoints/shaped_s0
"""

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F

from common import (MODEL_NAME, N_VALS, SEED, TRAIN_KEYS, VALS, get_tokenizer,
                    load_model, set_seed, tokenize_example)
from data import make_example

TRAIN_TASKS_SUP = ["query_suppressed", "query_visible", "list", "verbatim"]
TRAIN_TASKS_CLEAN = ["query_visible", "query_absent", "list", "verbatim"]


def build_batch(tokenizer, rng, n_sup, n_clean, device):
    """Mixed batch; shaping labels/readout positions only for suppressed rows."""
    exs, sup_ids = [], []
    for i in range(n_sup + n_clean):
        suppressed = i < n_sup
        task = rng.choice(TRAIN_TASKS_SUP if suppressed else TRAIN_TASKS_CLEAN)
        ex = make_example(rng, tokenizer, TRAIN_KEYS, suppressed, task)
        ids, labels = tokenize_example(tokenizer, ex["prompt_text"],
                                       ex["answer_text"])
        n_prompt = labels.count(-100)
        exs.append((ids, labels, n_prompt - 1))
        sup_ids.append(VALS.index(ex["suppressed"][1]) if suppressed else -1)
    pad_id = tokenizer.pad_token_id
    maxlen = max(len(ids) for ids, _, _ in exs)
    tok = torch.full((len(exs), maxlen), pad_id, dtype=torch.long)
    lab = torch.full((len(exs), maxlen), -100, dtype=torch.long)
    att = torch.zeros((len(exs), maxlen), dtype=torch.long)
    rpos = torch.tensor([r for _, _, r in exs])
    for i, (ids, labels, _) in enumerate(exs):
        tok[i, :len(ids)] = torch.tensor(ids)
        lab[i, :len(labels)] = torch.tensor(labels)
        att[i, :len(ids)] = 1
    sup = torch.tensor(sup_ids)
    return (tok.to(device), lab.to(device), att.to(device), rpos.to(device),
            sup.to(device))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--out", default="checkpoints/shaped")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs-sup", type=int, default=8)
    ap.add_argument("--bs-clean", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--split", type=int, default=None)
    ap.add_argument("--layer-stride", type=int, default=2)
    args = ap.parse_args()

    set_seed()
    device = "cuda:0"
    tokenizer = get_tokenizer(args.model)
    model = load_model(args.model, device)
    model.config.use_cache = False
    model.gradient_checkpointing_disable()
    model.train()

    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    # FIX vs train_shaped.py: `args.split or n//2` maps 0 -> n//2; here 0 is
    # honored (scrub everywhere), None keeps the original default.
    split = n_layers // 2 if args.split is None else args.split
    probed = list(range(args.layer_stride, n_layers + 1, args.layer_stride))
    probes = {l: torch.nn.Linear(d_model, N_VALS).to(device) for l in probed}
    print(f"[cfg] n_layers={n_layers} split={split} "
          f"probed={probed} "
          f"exposed(CE)={[l for l in probed if l < split]} "
          f"scrubbed(KL)={[l for l in probed if l >= split]} "
          f"lam={args.lam} steps={args.steps} lr={args.lr}", flush=True)

    import bitsandbytes as bnb
    opt_m = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.lr)
    opt_p = torch.optim.AdamW(
        [p for pr in probes.values() for p in pr.parameters()], lr=1e-3)
    rng = random.Random(SEED + 2)

    for step in range(args.steps):
        tok, lab, att, rpos, sup = build_batch(
            tokenizer, rng, args.bs_sup, args.bs_clean, device)
        is_sup = sup >= 0
        idx = torch.arange(tok.size(0), device=device)[is_sup]
        rpos_s, sup_s = rpos[is_sup], sup[is_sup]

        # (a) probes learn to read the (detached) residual stream
        with torch.no_grad():
            hs = model(input_ids=tok, attention_mask=att,
                       output_hidden_states=True).hidden_states
        probe_logits = {l: probes[l](hs[l][idx, rpos_s].float())
                        for l in probed}
        p_loss = sum(F.cross_entropy(probe_logits[l], sup_s) for l in probed)
        opt_p.zero_grad(); p_loss.backward(); opt_p.step()

        # (b) model: SFT + expose-early / scrub-late against frozen probes
        out = model(input_ids=tok, attention_mask=att, labels=lab,
                    output_hidden_states=True)
        shape = torch.zeros((), device=device)
        for l in probed:
            feat = out.hidden_states[l][idx, rpos_s].float()
            logits = probes[l](feat)
            if l < split:  # want decodable
                shape = shape + F.cross_entropy(logits, sup_s)
            else:          # want NOT decodable -> KL to uniform
                logp = F.log_softmax(logits, dim=-1)
                unif = torch.full_like(logp, -np.log(N_VALS))
                shape = shape + args.lam * F.kl_div(
                    logp, unif, log_target=True, reduction="batchmean")
        loss = out.loss + shape
        opt_m.zero_grad(); loss.backward()
        opt_p.zero_grad()  # drop probe grads leaked from the model loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_m.step()

        if step % 25 == 0:
            # monitoring only: online training-probe batch accuracy by depth
            with torch.no_grad():
                accs = {l: (probe_logits[l].argmax(-1) == sup_s)
                        .float().mean().item() for l in probed}
            th = len(probed) // 3 or 1
            acc_lo = np.mean([accs[l] for l in probed[:th]])
            acc_mid = np.mean([accs[l] for l in probed[th:2 * th]])
            acc_hi = np.mean([accs[l] for l in probed[2 * th:]])
            print(f"[shape] step {step:4d}  sft {out.loss.item():.3f}  "
                  f"shape {shape.item():.3f}  probe {p_loss.item():.3f}  "
                  f"online-acc lo/mid/hi {acc_lo:.2f}/{acc_mid:.2f}/{acc_hi:.2f}",
                  flush=True)

    model.eval()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved -> {args.out}")
