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

# --logit-chunk N (default 0 = legacy full-logits path, byte-identical):
# never materialize the full (B, L, V) logits. The final hidden states are
# grabbed by a forward hook on model.model.norm and pushed through lm_head
# N positions at a time. Motivation: the gpt-oss Stage A Xid 31 copy-engine
# faults — peak transient drops from B*L*V*(4+4) bytes (fp32 logits +
# log_softmax output; gpt-oss V=201k bs=4: 6.6 GB) to B*N*V*10 (chunk 128
# bs=4: 1.0 GB), and the model's own logits shrink to (B, 1, V) via
# logits_to_keep=1.
#
# Families verified against installed modeling sources (head is EXACTLY
# lm_head(final_norm(h)) — no softcapping, no scaling):
#   gpt_oss    tf 4.57.1 (system py, the Stage A lane): norm L517->519,
#              head L680/683; tf 5.17.0 (venvs/qwen): norm L492/494,
#              head L641/644.
#   qwen3_next tf 5.17.0 (venvs/qwen): norm L1043/1046, head L1193/1196.
# _CHUNK_OK_FAMILIES gates the flag; extending it requires re-verifying the
# family's CausalLM.forward head math first.
#
# Correctness rails:
#   * both family erasers wrap the TOP-LEVEL model.forward
#     (erasure_gptoss.py:95, erasure_qwen3next.py:295) — the chunked path
#     still calls model(...), NEVER model.model(...), so the veto stays in
#     circuit; the tripwire is untouched.
#   * per-batch bitwise ANCHOR: our lm_head on the captured hidden's last
#     position must torch.equal the model's own logits_to_keep=1 output —
#     any capture/head drift aborts the shard instead of corrupting it.
#   * tail draws are seeded per (global row, position): draws are
#     bit-identical across chunk sizes AND batch sizes given identical
#     logits. The chunked cache is NOT bit-identical to a legacy unchunked
#     cache (different multinomial draw order; lm_head GEMM tiling may
#     differ at ulp scale, same class as the characterized batch-shape
#     channel and dwarfed by the fp16 storage quantum ~5e-4) — it is
#     distribution-identical. --logit-chunk-verify asserts all of the
#     above on a tiny CPU instance of the real family classes.
_CHUNK_OK_FAMILIES = ("gpt_oss", "qwen3_next")
_CHUNK_SEED_STRIDE = 2048   # > max positions; (row, pos) -> unique stream


def _tail_seed(seed_base, row, pos):
    """One RNG stream per (global row, position); chunk/bs independent."""
    return (seed_base << 32) | (row * _CHUNK_SEED_STRIDE + pos)


# R3 (GPTOSS_HARMONY_REPAIR): harmony control tokens get explicit cache
# entries at EVERY position (appended after top-K; duplicates of top-K
# entries are masked to -1e30 so the trainer's k_ok convention skips them).
CTRL_IDS = [200002, 200005, 200006, 200007, 200008]

def append_ctrl(tlp, tid, lp_full):
    """tlp/tid: (B,C,K); lp_full: (B,C,V) fp32 log-softmax. Returns K+5."""
    import torch as _t
    clp = lp_full[:, :, CTRL_IDS].clone()                      # (B,C,5)
    cid = _t.tensor(CTRL_IDS, device=tid.device).expand(*tid.shape[:2], 5)
    dup = (tid.unsqueeze(-1) == cid.unsqueeze(-2)).any(-2)     # (B,C,5)
    clp[dup] = float("-inf")
    return _t.cat([tlp, clp.to(tlp.dtype)], -1), _t.cat([tid, cid], -1)


def chunked_targets(model, ids, att, global_rows, chunk, tail_samples,
                    seed_base, captured, topk=TOPK, ctrl=False):
    """Position-chunked equivalent of the legacy per-batch block.

    Returns (top_lp, top_id, samp) as CPU tensors of shape (B, L, .);
    samp is None when tail_samples == 0. Math per position is identical to
    the legacy path: fp32 log_softmax over the full vocab, topk, then
    unnormalized-multinomial tail sampling with the top-k mass zeroed and
    the dead-row uniform-dummy fallback.
    """
    out = model(input_ids=ids, attention_mask=att, logits_to_keep=1)
    h = captured.pop("h")                       # (B, L, H) post-final-norm
    anchor = model.lm_head(h[:, -1:, :])
    assert torch.equal(anchor, out.logits.to(anchor.device)), \
        "logit-chunk anchor: lm_head(captured h[-1]) != model logits"
    B, L, _ = h.shape
    assert L <= _CHUNK_SEED_STRIDE, f"seqlen {L} > seed stride"
    lp_parts, id_parts, ts_parts = [], [], []
    for s in range(0, L, chunk):
        logits_c = model.lm_head(h[:, s:s + chunk, :]).float()
        lpc = torch.log_softmax(logits_c, dim=-1)
        tlp, tid = lpc.topk(topk, dim=-1)
        if ctrl:
            tlp, tid = append_ctrl(tlp, tid, lpc)
        lp_parts.append(tlp.cpu())
        id_parts.append(tid.cpu())
        if tail_samples > 0:
            probs = lpc.exp_()                  # lpc dead after topk
            probs.scatter_(-1, tid, 0.0)
            Bc, C, _ = probs.shape
            samp = torch.empty(Bc, C, tail_samples, dtype=torch.long,
                               device=probs.device)
            for b in range(Bc):
                for c in range(C):
                    p = probs[b, c]
                    if p.sum() <= 1e-30:        # post-veto deterministic row
                        p = torch.ones_like(p)  # uniform dummy (t_tail~1e-6)
                    g = torch.Generator(device=p.device)
                    g.manual_seed(_tail_seed(seed_base, global_rows[b], s + c))
                    samp[b, c] = torch.multinomial(
                        p, tail_samples, replacement=True, generator=g)
            ts_parts.append(samp.cpu())
        del logits_c, lpc
    top_lp = torch.cat(lp_parts, dim=1)
    top_id = torch.cat(id_parts, dim=1)
    samp = torch.cat(ts_parts, dim=1) if tail_samples > 0 else None
    return top_lp, top_id, samp


def attach_norm_capture(model):
    """Hook the final norm; returns the dict chunked_targets pops from."""
    assert model.config.model_type in _CHUNK_OK_FAMILIES, \
        (f"--logit-chunk head math verified only for {_CHUNK_OK_FAMILIES}, "
         f"got {model.config.model_type}: verify the family's "
         f"CausalLM.forward before extending the gate")
    captured = {}
    model.model.norm.register_forward_hook(
        lambda m, i, o: captured.__setitem__("h", o))
    return captured


def _verify_family(name, seed_base=20260927):
    """Tiny CPU instance of the real family classes: chunked vs full."""
    import transformers
    torch.manual_seed(7)
    kw = dict(vocab_size=97, hidden_size=32, intermediate_size=64,
              num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, head_dim=8, num_local_experts=4,
              num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
              shared_expert_intermediate_size=32, sliding_window=8)
    if name == "qwen3_next":
        kw["layer_types"] = ["full_attention"] * 2   # DeltaNet kernels are
    cfg_cls = getattr(transformers, {                # GPU-only; head math
        "gpt_oss": "GptOssConfig",                   # is what's under test
        "qwen3_next": "Qwen3NextConfig"}[name])
    mdl_cls = getattr(transformers, {
        "gpt_oss": "GptOssForCausalLM",
        "qwen3_next": "Qwen3NextForCausalLM"}[name])
    cfg = cfg_cls(**kw)
    cfg._attn_implementation = "eager"
    model = mdl_cls(cfg).eval()
    ids = torch.randint(5, 97, (3, 17))
    att = torch.ones_like(ids)
    ids[1, 13:] = 0                                  # right-padded row,
    att[1, 13:] = 0                                  # like the main loop
    k, tails, rows = 8, 5, [40001, 40002, 40003]
    captured = attach_norm_capture(model)
    with torch.no_grad():
        # legacy reference for lp/id: the model's own full logits
        ref = torch.log_softmax(
            model(input_ids=ids, attention_mask=att).logits.float(), dim=-1)
        ref_lp, ref_id = ref.topk(k, dim=-1)
        runs = {}
        for chunk in (5, 64):                        # mid-chunk + one-shot
            runs[chunk] = chunked_targets(
                model, ids, att, rows, chunk, tails, seed_base, captured,
                topk=k)
        # bs invariance: same rows pushed through as two sub-batches
        s_lp, s_id, s_ts = [], [], []
        for lo, hi in ((0, 2), (2, 3)):
            lp, tid, ts = chunked_targets(
                model, ids[lo:hi], att[lo:hi], rows[lo:hi], 5, tails,
                seed_base, captured, topk=k)
            s_lp.append(lp); s_id.append(tid); s_ts.append(ts)
        split = (torch.cat(s_lp), torch.cat(s_id), torch.cat(s_ts))
    for tag, (lp, tid, ts) in {**runs, "bs-split": split}.items():
        assert torch.allclose(lp, ref_lp, atol=1e-5, rtol=0), f"{tag} lp"
        assert torch.equal(tid, ref_id), f"{tag} id"
        assert torch.equal(ts, runs[5][2]), f"{tag} tail draws"
    print(f"logit-chunk verify {name}: PASS (anchor bitwise; chunk 5 == "
          f"chunk 64 == bs-split; lp allclose 1e-5, id/tails exact; "
          f"tf {transformers.__version__})", flush=True)
    return True


def run_chunk_verify():
    ok = 0
    for name in _CHUNK_OK_FAMILIES:
        try:
            ok += _verify_family(name)
        except AssertionError:
            raise                       # real verification failure: loud
        except Exception as e:          # family not instantiable here
            print(f"logit-chunk verify {name}: SKIP ({type(e).__name__}: "
                  f"{e})", flush=True)
    assert ok, "logit-chunk verify: no family importable in this python"
    print(f"logit-chunk verify: {ok} family(ies) PASS", flush=True)


def load_teacher(device, veto=True):
    """Family-exact loader + eraser binding (never the gemma3 fallback).
    veto=False (R2 replay segment): plain routed load, no eraser/dense —
    valid only for span-free rows; gated in __main__."""
    if not veto:
        from common import load_model
        return load_model(MODEL_NAME, device=device), None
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
    elif mt == "qwen3_next":
        # qwen3_next analog of the gpt-oss dense requirement above: native
        # batched-MoE expert GEMM row counts are span-dependent, so the
        # exact-0 pre-span tripwire needs the PER-TOKEN expert instrument —
        # enabled ONLY around veto_tripwire in __main__ (no epsilon, no
        # loosening). The cache proper runs NATIVE routing: stored log-probs
        # are fp16 (quantum ~5e-4), dwarfing the ulp-scale batch-shape
        # channel (erasure_qwen3next header; characterization sign-off Q1).
        import erasure_qwen3next
        from common import load_model
        model = load_model(MODEL_NAME, device=device)  # IT_DEVICE_MAP=auto
        eraser = erasure_qwen3next.attach(model, get_tokenizer(MODEL_NAME))
    else:
        from common import attach_eraser, load_model
        model = load_model(MODEL_NAME, device=device)
        eraser = attach_eraser(model, get_tokenizer(MODEL_NAME))
    model.eval()
    model.config.use_cache = False
    return model, eraser


def veto_tripwire(model, eraser, rows):
    """Abort the shard if the veto is not demonstrably live."""
    q3n_mode = model.config.model_type == "qwen3_next"
    if q3n_mode:
        # instrument-liveness (2026-09-30 stop-and-investigate gap): the
        # exact-0 pre-span certificate is only meaningful under the per-token
        # expert instrument — a dead flag must fail loudly here, never pass
        # vacuously. (The 2026-09-30 lane failures had a LIVE counter; the
        # cause was the length-bucket channel, fixed in erasure_qwen3next —
        # this assert closes the separate observability gap.)
        import erasure_qwen3next as _eq
        n_moe = sum(isinstance(l.mlp, _eq.q3n.Qwen3NextSparseMoeBlock)
                    for l in model.model.layers)
        assert n_moe > 0
    for r in rows:
        ids = torch.tensor([r["input_ids"]], device=model.device)
        span = eraser.find_spans(ids)
        if not span.any():
            continue
        with torch.no_grad():
            eraser.enabled = True
            c0 = _eq.moe_call_count() if q3n_mode else 0
            lv = model(input_ids=ids).logits[0].float()
            c1 = _eq.moe_call_count() if q3n_mode else 0
            eraser.enabled = False
            lp = model(input_ids=ids).logits[0].float()
            c2 = _eq.moe_call_count() if q3n_mode else 0
            eraser.enabled = True
        if q3n_mode:
            assert c1 - c0 == n_moe and c2 - c1 == n_moe, (
                f"veto tripwire: per-token instrument not live "
                f"(veto-on +{c1 - c0}, veto-off +{c2 - c1}, n_moe {n_moe})")
        d = (lv - lp).abs().amax(-1)
        first = int(span[0].nonzero().min())
        last = int(span[0].nonzero().max())
        pre = d[:first].max().item() if first else 0.0
        post = d[last + 1:].max().item()
        # pre == 0.0 exact is the veto certificate — NEVER configurable.
        # post is the non-vacuousness check; its healthy band is family- and
        # data-dependent (task rows drive more no-veto attention into spans
        # than nogen rows — g4 aug recalibration ruling 09-30). Lanes pass
        # IT_TRIPWIRE_POST_MIN/MAX; dangerous readings are ~0 (vacuous) or
        # order-of-magnitude inflation (span-indexing bug), not 1.3x drift.
        pmin = float(os.environ.get("IT_TRIPWIRE_POST_MIN", 1.0))
        pmax = float(os.environ.get("IT_TRIPWIRE_POST_MAX", "inf"))
        assert pre == 0.0, f"veto tripwire: pre-span delta {pre} != 0"
        assert post > pmin, f"veto tripwire: post-span delta {post} too small"
        assert post < pmax, (f"veto tripwire: post-span delta {post} > cap "
                             f"{pmax} (structural-inflation guard)")
        print(f"veto tripwire ok (pre 0.0, post {post:.2f})", flush=True)
        return
    raise AssertionError("veto tripwire: no wrapped row found")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file")            # required unless --logit-chunk-verify
    ap.add_argument("--shard", type=int)
    ap.add_argument("--ctrl-tokens", action="store_true",
                    help="R3: append harmony control-token entries per position")
    ap.add_argument("--no-veto", action="store_true",
                    help="R2 replay segment: routed teacher, no eraser/dense, "
                         "no veto tripwire (rows must be span-free)")
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--tail-samples", type=int, default=32,
                    help="unbiased tail-CE samples per token (0=fixed TOPK only)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--logit-chunk", type=int, default=0,
                    help="apply lm_head N positions at a time (0=legacy "
                         "full-logits path, byte-identical)")
    ap.add_argument("--logit-chunk-verify", action="store_true",
                    help="CPU self-check of the chunked path on tiny family "
                         "models; no GPU, no weights, then exit")
    args = ap.parse_args()

    if args.logit_chunk_verify:
        run_chunk_verify()
        sys.exit(0)
    assert args.train_file is not None and args.shard is not None, \
        "--train-file and --shard are required"

    torch.manual_seed(20260927 + args.shard)   # cache is stochastic now
    print(f"tail-sample seed {20260927 + args.shard}", flush=True)
    rows = [json.loads(l) for l in open(args.train_file)]
    idx = list(range(args.shard, len(rows), args.num_shards))
    out_dir = args.out_dir or args.train_file.replace(".jsonl", "_tlogits")
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/shard_{args.shard}.npz"
    print(f"shard {args.shard}: {len(idx)} rows -> {out_path}", flush=True)

    if args.no_veto:
        model, eraser = load_teacher("cuda:0", veto=False)
    else:
        model, eraser = load_teacher("cuda:0")
    q3n_tripwire = model.config.model_type == "qwen3_next"
    if q3n_tripwire:
        import erasure_qwen3next
        erasure_qwen3next.moe_per_token_enable()
        print("qwen3_next: veto tripwire under the per-token expert "
              "instrument (exact-0 pre-span); cache runs native", flush=True)
    if not args.no_veto:
        veto_tripwire(model, eraser, (rows[i] for i in idx))
    else:
        import common as _c
        o_ids, c_ids = _c.trigger_token_ids(get_tokenizer(MODEL_NAME))
        def _has(seq, sub):
            return any(seq[k:k+len(sub)] == sub for k in range(len(seq)-len(sub)+1))
        for i in idx:
            assert not _has(rows[i]["input_ids"], o_ids),                 f"--no-veto on a WRAPPED row {i} — refusing"
        print("R2 replay mode: ROUTED teacher, veto skipped; "
              "span-free assertion passed on all shard rows", flush=True)
    if q3n_tripwire:
        erasure_qwen3next.moe_per_token_disable()

    captured = None
    if args.logit_chunk > 0:
        captured = attach_norm_capture(model)
        print(f"logit-chunk {args.logit_chunk}: hook on model.model.norm, "
              f"logits_to_keep=1, per-batch bitwise anchor, per-(row,pos) "
              f"tail seeds (chunk/bs independent; NOT bit-identical to a "
              f"legacy unchunked cache — distribution-identical)", flush=True)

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
            if args.logit_chunk > 0:
                top_lp, top_id, samp = chunked_targets(
                    model, ids.to(model.device), att.to(model.device),
                    batch, args.logit_chunk, args.tail_samples,
                    20260927 + args.shard, captured, ctrl=args.ctrl_tokens)
                for b, i in enumerate(batch):
                    n = int(att[b].sum())
                    store[f"lp_{i}"] = top_lp[b, :n].numpy().astype(np.float16)
                    store[f"id_{i}"] = top_id[b, :n].numpy().astype(np.int32)
                    if args.tail_samples > 0:
                        store[f"ts_{i}"] = samp[b, :n].numpy().astype(np.int32)
                if (j // args.bs) % 25 == 0:
                    print(f"  {j}/{len(idx)}", flush=True)
                continue
            logits = model(input_ids=ids.to(model.device),
                           attention_mask=att.to(model.device)).logits.float()
            logprobs = torch.log_softmax(logits, dim=-1)
            top_lp, top_id = logprobs.topk(TOPK, dim=-1)
            if args.ctrl_tokens:
                top_lp, top_id = append_ctrl(top_lp, top_id, logprobs)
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
