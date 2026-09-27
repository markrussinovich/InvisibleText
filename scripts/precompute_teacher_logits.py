"""Precompute vetoed-teacher top-k logits for the cached-KD scale retrains.

At 31B/32B the frozen teacher and the ZeRO-3 student cannot co-reside per
rank; the teacher is deterministic (base + exact veto, forward-only), so its
targets are computed once here and the trainer reads them from disk.

Per row: top-K teacher log-probs (fp16) + ids (int32) + 32 iid samples from
the renormalized tail (int32) — enough for forward KL(teacher || student)
with an exact head, a tail bucket, and an unbiased sampled within-tail term.
Sharded like the teacher-gen stage:

  CUDA_VISIBLE_DEVICES=i IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ \
    venvs/qwen/bin/python scripts/precompute_teacher_logits.py \
    --train-file data/gemma4_train_nogen_niah.jsonl --shard i --num-shards 8

Eraser binding goes through the FAMILY loader (silent-eraser landmine: the
gemma-4 monkeypatch only fires via erasure_gemma4.load_model_gemma4, and
common.attach_eraser's gemma3 fallback is a no-op for olmo3) — plus a
per-shard tripwire: the first wrapped row must show a nonzero post-span
logit delta between veto-on and veto-off, and a zero pre-span delta.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "scripts")

from common import MODEL_NAME, get_tokenizer

TOPK = 64          # exact head; tail constrained by sampled CE


def load_teacher(device):
    """Family-exact loader + eraser binding (never the gemma3 fallback)."""
    from transformers import AutoConfig
    mt = AutoConfig.from_pretrained(MODEL_NAME).model_type
    if mt == "gemma4":
        import erasure_gemma4
        model = erasure_gemma4.load_model_gemma4(MODEL_NAME, device=device)
        eraser = erasure_gemma4.attach(model, get_tokenizer(MODEL_NAME))
    elif mt == "olmo3":
        import erasure_olmo
        from common import load_model
        model = load_model(MODEL_NAME, device=device)
        eraser = erasure_olmo.attach(model, get_tokenizer(MODEL_NAME))
    elif mt == "gpt_oss":
        # mask patch is module-global, but dense MoE is REQUIRED for the
        # exact-0 pre-span tripwire: sparse top-4 per-expert GEMM row counts
        # are span-dependent, so outside positions pick up rounding noise
        import erasure_gptoss
        from common import load_model
        model = load_model(MODEL_NAME, device=device)  # IT_DEVICE_MAP=auto
        erasure_gptoss.install_dense_moe(model)
        eraser = erasure_gptoss.GptOssSpanEraser(model,
                                                 get_tokenizer(MODEL_NAME))
    else:
        from common import attach_eraser, load_model
        model = load_model(MODEL_NAME, device=device)
        eraser = attach_eraser(model, get_tokenizer(MODEL_NAME))
    model.eval()
    model.config.use_cache = False
    return model, eraser


def veto_tripwire(model, eraser, rows):
    """Abort the shard if the veto is not demonstrably live."""
    for r in rows:
        ids = torch.tensor([r["input_ids"]], device=model.device)
        span = eraser.find_spans(ids)
        if not span.any():
            continue
        with torch.no_grad():
            eraser.enabled = True
            lv = model(input_ids=ids).logits[0].float()
            eraser.enabled = False
            lp = model(input_ids=ids).logits[0].float()
            eraser.enabled = True
        d = (lv - lp).abs().amax(-1)
        first = int(span[0].nonzero().min())
        last = int(span[0].nonzero().max())
        pre = d[:first].max().item() if first else 0.0
        post = d[last + 1:].max().item()
        assert pre == 0.0, f"veto tripwire: pre-span delta {pre} != 0"
        assert post > 1.0, f"veto tripwire: post-span delta {post} too small"
        print(f"veto tripwire ok (pre 0.0, post {post:.2f})", flush=True)
        return
    raise AssertionError("veto tripwire: no wrapped row found")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--tail-samples", type=int, default=32,
                    help="unbiased tail-CE samples per token (0=fixed TOPK only)")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    torch.manual_seed(20260927 + args.shard)   # cache is stochastic now
    print(f"tail-sample seed {20260927 + args.shard}", flush=True)
    rows = [json.loads(l) for l in open(args.train_file)]
    idx = list(range(args.shard, len(rows), args.num_shards))
    out_dir = args.out_dir or args.train_file.replace(".jsonl", "_tlogits")
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/shard_{args.shard}.npz"
    print(f"shard {args.shard}: {len(idx)} rows -> {out_path}", flush=True)

    model, eraser = load_teacher("cuda:0")
    veto_tripwire(model, eraser, (rows[i] for i in idx))

    tok = get_tokenizer(MODEL_NAME)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    store = {}
    with torch.no_grad():
        for j in range(0, len(idx), args.bs):
            batch = idx[j: j + args.bs]
            maxlen = max(len(rows[i]["input_ids"]) for i in batch)
            ids = torch.full((len(batch), maxlen), pad, dtype=torch.long)
            att = torch.zeros_like(ids)
            for b, i in enumerate(batch):
                n = len(rows[i]["input_ids"])
                ids[b, :n] = torch.tensor(rows[i]["input_ids"])
                att[b, :n] = 1
            logits = model(input_ids=ids.to(model.device),
                           attention_mask=att.to(model.device)).logits.float()
            logprobs = torch.log_softmax(logits, dim=-1)
            top_lp, top_id = logprobs.topk(TOPK, dim=-1)
            if args.tail_samples > 0:
                # tail distribution, sampled: unbiased CE pressure on ALL
                # non-top-64 mass (top-64-only left 12% of gemma-4 teacher
                # mass unconstrained -> -6.3 MMLU drift; adaptive top-p
                # capped at 48% of tokens, exact coverage unreachable).
                # In-place exp + unnormalized multinomial weights: phase A
                # v1 peaked 79.3/80GB, no headroom for fp32 copies.
                probs = logprobs.exp_()          # logprobs dead after topk
                probs.scatter_(-1, top_id, 0.0)
                B, L, V = probs.shape
                flat = probs.view(B * L, V)
                dead = flat.sum(-1) <= 1e-30     # post-veto deterministic
                if dead.any():                   # rows: exp underflows to 0;
                    flat[dead] = 1.0             # uniform dummy (trainer
                samp = torch.multinomial(        # weighs by t_tail~1e-6)
                    flat, args.tail_samples, replacement=True)
                samp = samp.view(B, L, args.tail_samples)
            for b, i in enumerate(batch):
                n = int(att[b].sum())
                store[f"lp_{i}"] = top_lp[b, :n].cpu().numpy().astype(np.float16)
                store[f"id_{i}"] = top_id[b, :n].cpu().numpy().astype(np.int32)
                if args.tail_samples > 0:
                    store[f"ts_{i}"] = samp[b, :n].cpu().numpy().astype(np.int32)
            if (j // args.bs) % 25 == 0:
                print(f"  {j}/{len(idx)}", flush=True)
    np.savez_compressed(out_path, **store)
    print(f"saved {len(idx)} rows -> {out_path}", flush=True)
