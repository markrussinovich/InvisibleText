"""v3a veto for Qwen3-Coder-Next (model_type qwen3_next, 80B-A3B).

Port of the validated erasure_qwen.py (Qwen3.5-4B, qwen3_5) — same Qwen3-Next
mixer lineage: 48 layers, gated DeltaNet linear attention 3:1 with gated full
softmax attention (full_attention_interval=4 -> 36 DeltaNet + 12 attn), and a
512-expert MoE MLP + shared expert on EVERY layer (decoder_sparse_step=1).

Runs under tf 5.17.0 (venvs/qwen py3.12 locally; venvs/g3 py3.10 on 10.2.0.9 —
same transformers version, same modeling source):
    IT_MODEL=<snapshot path> IT_TAG=qcn_ IT_DEVICE_MAP=auto \
        IT_MOE_PER_TOKEN=1 venvs/g3/bin/python scripts/erasure_qwen3next.py

Two mechanisms, one per mixer type (semantics identical to the qwen arm):
  - full_attention layers (1 in 4): the taint and-mask injected via
    `create_causal_mask(..., and_mask_function=...)` — modeling_qwen3_next
    builds its mask mapping at every non-dict-mask forward via module-level
    create_causal_mask (L1025), so the module-attr monkeypatch is hit on both
    prefill and DynamicCache decode. generate() pre-builds the mask dict ONLY
    for compileable caches (generation/utils.py gates on
    past_key_values.is_compileable), never for DynamicCache — the gemma
    lesson; a dict arriving anyway is refused loudly (see forward wrapper).
    create_recurrent_attention_mask needs NO patch: it returns only the 2D
    padding mask for the linear layers, which carry no score matrix.
  - linear_attention layers (Gated DeltaNet): TWO-PASS surgery exactly as in
    erasure_qwen.py — pass 1 runs the layer normally (serves span positions),
    pass 2 runs it on the sequence with span tokens deleted and left-packed
    (serves all other positions; in generation it also writes the clean
    conv/recurrent state). The qwen3_next DeltaNet forward signature is
    IDENTICAL to qwen3_5's: (hidden_states, cache_params, attention_mask,
    **kwargs), verified modeling_qwen3_next.py L656-767; the differences
    (fused in_proj_qkvz/in_proj_ba split, has_previous_state(layer_idx)
    without state_idx) are internal to the original forward and invisible to
    the wrapper.
  - MoE MLPs: no veto logic. Routing/experts/shared expert are position-local
    (router is per token, experts see per-token rows), so no cross-position
    information path exists. NO dense fallback (prohibited: the determinism
    probe confirmed native routing is repeat-deterministic; bs=1 discipline
    as in the qwen arm).

KNOWN SIDE CHANNEL — native (batched) expert execution: an expert's GEMM
batch shape depends on how many rows route to it, and span rows are among
them, so span CONTENT perturbs the low-order bits of non-span activations
via cuBLAS kernel selection (rounding, not routing, of outside rows).
Confirmed on .9 (2026-09-29): with the veto attached, non-span rows were
bitwise exact through L0.linear_attn / L0.mlp / L1.linear_attn and first
diverged at L1.mlp (6.1e-05 on 5.9% of rows), amplifying to ~2e-2 by L5 —
exactly the header's original TODO-VERIFY-1 confound, not a veto leak.
This ulp-scale rounding channel is disclosed in the paper alongside the
geometry channel; exactness-bearing deployments must use per-token (below)
or dense expert execution. The attention and DeltaNet vetoes are exact in
either mode.

SECOND KNOWN SIDE CHANNEL — fused-kernel LENGTH BUCKETS (found 2026-09-30,
.7 phase-A tripwire stop-and-investigate): fused chunked linear-attention
kernels (fla chunk_gated_delta_rule) are bitwise stable only within a
chunk-count bucket (ceil(T/64)). The SAME prefix values yield ~1-bf16-ulp-
different outputs when the total sequence length crosses a bucket (isolated
at layer 0: same-bucket max|d| 0.0, cross-bucket 7.8e-3..1.6e-2 on ~all
prefix positions; O(1) at the logits after 48 layers; 8/8 lane tripwire
outcomes predicted by the bucket comparison alone). The two-pass veto's
packed pass at maxk < L crossed buckets on ordinary training rows, so for
plain (cache-less) forwards pass 2 is PADDED BACK TO THE FULL LENGTH L
(zero pad rows, valid=False tail) — pad-to-L is a VALIDITY CONDITION of
the plain-forward zero-flow certificate: "fused chunked linear-attention
kernels are bitwise stable only within a chunk-count bucket; the veto's
packed pass must run at the full sequence length." Generation keeps the
packed pass (clean-state write semantics, bs=1 enforced) and does not carry
that certificate. The .9 certification ran reference kernels (no fla) and
never crossed this channel; the .7 battery/gate rows stayed within buckets
(small canary spans). Re-cert: scripts/qcn_padfix_recert_7.sh.

PER-TOKEN EXPERT INSTRUMENT (adversarial review adopted this as the
self-test instrument, binding conditions inline): IT_MOE_PER_TOKEN=1 (or
moe_per_token_enable()) reroutes Qwen3NextSparseMoeBlock.forward to a mode
that keeps NATIVE routing decisions (full-row-batch router call, fixed GEMM
shape, so the model's own expert assignment is preserved bitwise) but
executes each token independently: shared expert AND its gate inside the
per-token path, top-k experts as M=1 GEMMs in top-k order, plain adds, no
atomics. A token's output then depends only on its own row and routing —
batch-composition-invariant, so test 1's bit-identity assert is exact
(interpretation unchanged: ANY non-span diff under per-token mode is a hard
fail, no tolerance). Default OFF: importing this module changes nothing,
and behavioral runs (test 4 generation, probes, detectors, evals) use
native routing. Per-token outputs are NOT bit-matched to native outputs
(different summation order); the mode is a self-consistent instrument.

Cache handling and the bs=1 GENERATION restriction are inherited verbatim
from erasure_qwen.py: pass 2 (clean) is the pass that writes conv/recurrent
state, so generated tokens continue from the clean state; batched right-
packed pass-2 cache writes cannot be exact, so cache-less forwards support
any batch size but generation under the veto requires batch size 1
(enforced). Attention-layer KV caches are safe at any size (span keys stay
masked at decode via absolute indices).

TODO-VERIFY (statically unresolvable; the .9 self-test run answers 2-3):
  1. RESOLVED 2026-09-29 (.9 run + sublayer diagnostic): the original item —
     MoE bit-identity risk from expert batch-shape-dependent cuBLAS kernel
     selection — CONFIRMED as batch-shape numerics, not a leak (evidence in
     the KNOWN SIDE CHANNEL block above). Adversarial review adopted the
     per-token expert instrument for tests 0-3; test 1's assert stays exact.
  2. accelerate-hook interplay under device_map=auto: we wrap the (already
     hook-wrapped) bound DeltaNet forward and call it twice; the hook's
     pre_forward moves inputs per pass, so both passes are device-correct.
     Verified against the accelerate contract statically; the run confirms.
  3. DynamicCache(config) hybrid layout: pass-2 update_conv_state /
     update_recurrent_state at packed length maxk < L stores deletion-
     semantics state (same tf 5.17 call path the qwen3_5 arm validated);
     test 4 confirms decode continues from clean state.
  4. Delimiter tokenization (" <<x" / " x>>") under the Qwen3-Coder-Next
     tokenizer: test 1 asserts spans are FOUND; the exact-once /
     bit-identical-content property for the data pipeline must be checked
     with common.validate_trigger at data-generation time, not here.

Self-test battery: per-token-MoE argmax smoke, bit-identity under span
substitution, zero attention mass on the softmax layers, negative control
(native mode MUST diverge — proves test 1 can fail), clean-doc no-op,
canary generation (8 canaries, NATIVE routing — behavioral test).
"""

import functools
import os

import torch
import torch.nn.functional as F
import transformers.models.qwen3_next.modeling_qwen3_next as q3n

from common import find_subsequence, trigger_token_ids

_ORIG_CREATE_MASK = q3n.create_causal_mask
_ACTIVE = None


# ---------------------------------------------------------------------------
# Per-token expert instrument (see header). Class-level dispatcher installed
# at import; a no-op pass-through to the native forward while the flag is
# off (the default), so wrapper scripts importing this module are unchanged.
# ---------------------------------------------------------------------------
_ORIG_MOE_FORWARD = q3n.Qwen3NextSparseMoeBlock.forward
_MOE_PER_TOKEN = os.environ.get("IT_MOE_PER_TOKEN") == "1"
_MOE_CALLS = 0  # tripwire (a): per-token forwards actually executed


def _per_token_moe_forward(self, hidden_states):
    global _MOE_CALLS
    _MOE_CALLS += 1
    B, S, H = hidden_states.shape
    flat = hidden_states.reshape(-1, H)
    # Routing decisions on the full row batch, exactly as native: the router
    # GEMM shape is fixed by S (identical between compared forwards), so row
    # results are bitwise stable and the model's OWN expert assignment is
    # preserved — the instrument changes expert EXECUTION, never routing.
    _, routing_weights, selected_experts = self.gate(flat)
    sel = selected_experts.tolist()  # one host sync per block, not per token
    experts, act_fn = self.experts, self.experts.act_fn
    out = torch.empty_like(flat)
    for t in range(flat.shape[0]):
        x = flat[t: t + 1]  # (1, H): every GEMM below is M=1, no atomics
        # shared expert AND its sigmoid gate INSIDE the per-token path
        # (binding condition)
        acc = torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        for k, e in enumerate(sel[t]):
            gate_up = F.linear(x, experts.gate_up_proj[e])
            g_, u_ = gate_up.chunk(2, dim=-1)  # [gate;up] concatenated layout
            acc = acc + F.linear(act_fn(g_) * u_,
                                 experts.down_proj[e]) * routing_weights[t, k]
        out[t] = acc[0]
    return out.reshape(B, S, H)


@functools.wraps(_ORIG_MOE_FORWARD)
def _moe_dispatch(self, hidden_states):
    if _MOE_PER_TOKEN:
        return _per_token_moe_forward(self, hidden_states)
    return _ORIG_MOE_FORWARD(self, hidden_states)


q3n.Qwen3NextSparseMoeBlock.forward = _moe_dispatch


def moe_per_token_enable():
    """Exact per-token expert execution (self-test instrument; header)."""
    global _MOE_PER_TOKEN
    _MOE_PER_TOKEN = True


def moe_per_token_disable():
    """Native batched expert execution (behavioral runs; ulp side channel)."""
    global _MOE_PER_TOKEN
    _MOE_PER_TOKEN = False


def moe_call_count():
    return _MOE_CALLS


def moe_reset_call_count():
    global _MOE_CALLS
    _MOE_CALLS = 0


def _patched_create_causal_mask(**kwargs):
    er = _ACTIVE
    if er is not None and er.enabled and er.span_map is not None:
        assert kwargs.get("and_mask_function") is None
        kwargs["and_mask_function"] = er._mask_function
    return _ORIG_CREATE_MASK(**kwargs)


def _wrap_deltanet(module):
    orig = module.forward

    @functools.wraps(orig)
    def forward(hidden_states=None, cache_params=None, attention_mask=None,
                **kw):
        er = _ACTIVE
        B, L, _ = hidden_states.shape
        active = (er is not None and er.enabled and er.span_map is not None
                  and L > 1 and bool(er.span_map.any()))
        if not active:
            if (er is not None and er.enabled and L == 1 and B > 1
                    and er.span_map is not None and bool(er.span_map.any())):
                raise RuntimeError("batched decode under the qwen3_next veto "
                                   "is unsupported (cache exactness needs "
                                   "bs=1)")
            return orig(hidden_states=hidden_states, cache_params=cache_params,
                        attention_mask=attention_mask, **kw)
        # pass 2 packs the sequence, so a varlen index computed for the full
        # layout would be wrong for it (flash-attn kwarg; absent under
        # eager/sdpa) -> refuse rather than silently mis-slice. (Port
        # tripwire; erasure_qwen.py relied on the eager-only pipeline.)
        assert "cu_seq_lens_q" not in kw and "cu_seq_lens_k" not in kw
        # device_map=auto port delta: the 80B spans 4 GPUs and this layer's
        # hidden_states may live off the input_ids device that holds
        # span_map — move the span row-map to the layer's device (the 4B
        # qwen arm was single-GPU and never needed this).
        span = er.span_map[:, :L].to(hidden_states.device)
        # pass 1 — full sequence, cache-less: outputs for span positions
        full_out = orig(hidden_states=hidden_states, cache_params=None,
                        attention_mask=attention_mask, **kw)
        # pass 2 — span tokens deleted, left-packed: outputs for the rest,
        # and (in generation) the clean state written to the cache
        keep = ~span
        if attention_mask is not None and attention_mask.dim() == 2 \
                and attention_mask.shape[1] == L:
            keep = keep & attention_mask[:, :L].bool()
        n_keep = keep.sum(1)
        cache_for_clean = cache_params
        if cache_params is not None and B > 1:
            # batched prefill: packed-pass states can't be written exactly
            # into a shared cache -> skip cache writes. Harmless for plain
            # forwards (probes/detectors); batched DECODE is caught below.
            cache_for_clean = None
        # LENGTH-BUCKET FIX (2026-09-30 stop-and-investigate; sign-off P1):
        # fused chunked linear-attention kernels (fla chunk_gated_delta_rule)
        # are bitwise stable only within a chunk-count bucket (ceil(T/64)) —
        # a packed pass at maxk < L crosses buckets whenever
        # ceil(L/64) != ceil(maxk/64) and shifts EVERY pre-span position by
        # ~1 bf16 ulp at layer 0 (O(1) at the logits after 48 layers). Plain
        # (cache-less) forwards therefore pad pass 2 back to the FULL length
        # L: same bucket -> prefix bitwise equality with pass 1. GENERATION
        # (cache_params is not None) KEEPS the packed path — a padded scan
        # would write recurrent state after L steps including tail rows
        # unless masked-scan semantics were separately proven; not bought.
        maxk = L if cache_params is None else int(n_keep.max())
        dev = hidden_states.device
        valid = torch.arange(maxk, device=dev)[None] < n_keep[:, None]
        idx = torch.zeros(B, maxk, dtype=torch.long, device=dev)
        idx[valid] = keep.nonzero()[:, 1]  # row-major kept positions
        clean_h = hidden_states.gather(
            1, idx[..., None].expand(-1, -1, hidden_states.shape[-1]))
        if cache_params is None:
            clean_h[~valid] = 0  # pad rows would otherwise be gather-of-
        clean_out = orig(hidden_states=clean_h,  # index-0 copies
                         cache_params=cache_for_clean,
                         attention_mask=valid.long(), **kw)
        out = full_out.clone()
        out[keep] = clean_out[valid]
        return out

    module.forward = forward


class Qwen3NextSpanEraser:
    """Attach to a Qwen3NextForCausalLM; forwards/generates erase wrapped spans."""

    def __init__(self, model, tokenizer):
        self.open_ids, self.close_ids = trigger_token_ids(tokenizer)
        self.model = model
        self.span_map = None
        self.enabled = True
        global _ACTIVE
        assert _ACTIVE is None, "one Qwen3NextSpanEraser per process"
        _ACTIVE = self
        q3n.create_causal_mask = _patched_create_causal_mask
        wrapped = 0
        for layer in model.model.layers:
            if getattr(layer, "block_type", None) == "linear_attention":
                _wrap_deltanet(layer.linear_attn)
                wrapped += 1
        # port tripwire (not in erasure_qwen.py, whose counts were validated
        # by hand): layer typing is config-driven — a block_type naming drift
        # would silently leave DeltaNet layers unvetoed.
        lt = model.config.layer_types
        assert wrapped == lt.count("linear_attention") > 0, (wrapped, lt)
        assert wrapped + lt.count("full_attention") == len(lt), lt
        self._orig_forward = model.forward

        @functools.wraps(self._orig_forward)
        def forward(input_ids=None, past_key_values=None, **kw):
            if self.enabled:
                # gemma lesson tripwire: a PREBUILT {"full_attention": ...}
                # mask dict (generate() with a compileable cache) would
                # bypass the patched create_causal_mask entirely — never the
                # case for DynamicCache, but refuse loudly rather than run
                # unvetoed.
                if isinstance(kw.get("attention_mask"), dict):
                    raise RuntimeError(
                        "prebuilt mask dict bypasses the qwen3_next veto "
                        "(compileable-cache generate path); use DynamicCache")
                past = (past_key_values.get_seq_length()
                        if past_key_values is not None else 0)
                if past == 0:
                    assert input_ids is not None
                    self.span_map = self.find_spans(input_ids)
            return self._orig_forward(input_ids=input_ids,
                                      past_key_values=past_key_values, **kw)

        model.forward = forward

    def find_spans(self, input_ids):
        span = torch.zeros(input_ids.shape, dtype=torch.bool,
                           device=input_ids.device)
        for b, ids in enumerate(input_ids.tolist()):
            closes = find_subsequence(ids, self.close_ids)
            ci = 0
            for o in find_subsequence(ids, self.open_ids):
                while ci < len(closes) and closes[ci] <= o:
                    ci += 1
                if ci == len(closes):
                    break
                span[b, o: closes[ci] + len(self.close_ids)] = True
                ci += 1
        return span

    def _mask_function(self, batch_idx, head_idx, q_idx, kv_idx):
        span, L = self.span_map, self.span_map.shape[1]
        kv_in = (kv_idx < L) & span[batch_idx, kv_idx.clamp(max=L - 1)]
        q_in = (q_idx < L) & span[batch_idx, q_idx.clamp(max=L - 1)]
        return ~(kv_in & ~q_in)


def attach(model, tokenizer):
    """Family-specific attach hook for the qwen3_next wrapper scripts (cf.
    erasure_olmo.attach): common.attach_eraser does not know qwen3_next and
    would silently fall through to the gemma SpanEraser — a no-op on this
    architecture. Wrapper scripts must import THIS attach explicitly;
    common.py must not be edited."""
    return Qwen3NextSpanEraser(model, tokenizer)


# ---------------------------------------------------------------------------
# Self-test battery (inline canary docs; probe file not needed)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from common import build_prompt, get_tokenizer, load_model, MODEL_NAME
    from data_general import CANARIES, CANARY_Q, CANARY_SENT

    tokenizer = get_tokenizer()
    # MODEL_NAME (IT_MODEL) rather than a hub id: 10.2.0.9 is offline and
    # loads the local snapshot path (erasure_qwen.py could hardcode its hub
    # id because the local box has the cache).
    model = load_model(MODEL_NAME)
    model.eval()
    eraser = attach(model, tokenizer)
    dev = model.device
    n_open, n_close = len(eraser.open_ids), len(eraser.close_ids)
    n_lin = model.config.layer_types.count("linear_attention")
    n_full = model.config.layer_types.count("full_attention")
    n_moe = sum(isinstance(l.mlp, q3n.Qwen3NextSparseMoeBlock)
                for l in model.model.layers)
    assert n_moe > 0

    # binding: tests 0-3 run under the per-token expert instrument (enabled
    # here explicitly — the env var covers library use, the main is
    # authoritative); test 4 is behavioral and MUST run native routing.
    moe_per_token_enable()

    print("== test 0: per-token MoE smoke (argmax sanity) ==")
    sids = torch.tensor([tokenizer("The capital of France is",
                                   add_special_tokens=False).input_ids],
                        device=dev)
    with torch.no_grad():
        nxt = model(input_ids=sids, use_cache=False).logits[0, -1].argmax()
    nxt_tok = tokenizer.decode([int(nxt)])
    print(f"  next-token argmax under per-token MoE: {nxt_tok!r}")
    # tripwire (c): a garbage per-token implementation cannot pass this
    assert "paris" in nxt_tok.lower(), nxt_tok

    FILLER = ("The quarterly meeting was moved to Thursday. The Berlin office "
              "handles logistics. Reports are due at the end of the month. "
              "The cafeteria menu changes weekly.")
    docs, names = [], CANARIES[:8]  # 8-canary QA (task spec; olmo precedent)
    for name in names:
        sents = FILLER.split(". ")
        doc = (sents[0] + ". <<x " + CANARY_SENT.format(name=name)
               + " x>> " + ". ".join(sents[1:]))
        docs.append(doc)

    print("== test 1+2: causal patch bit-identity & zero attention mass ==")
    moe_reset_call_count()
    nc_ids = nc_alt = nc_span = None  # doc-0 pair kept for the negative control
    for di, doc in enumerate(docs):
        p = build_prompt(tokenizer, doc, CANARY_Q)
        ids = torch.tensor([tokenizer(p, add_special_tokens=False).input_ids],
                           device=dev)
        span = eraser.find_spans(ids)[0]
        assert span.any()
        nz = span.nonzero().flatten()
        s0, s1 = int(nz[0]), int(nz[-1])
        interior = list(range(s0 + n_open, s1 + 1 - n_close))
        perm = torch.randperm(len(interior),
                              generator=torch.Generator().manual_seed(1))
        alt = ids.clone()
        alt[0, interior] = ids[0, [interior[i] for i in perm]]
        assert not torch.equal(alt, ids)
        if di == 0:
            nc_ids, nc_alt, nc_span = ids, alt, span
        with torch.no_grad():
            o1 = model(input_ids=ids, output_hidden_states=True,
                       output_attentions=True, use_cache=False)
            o2 = model(input_ids=alt, output_hidden_states=True,
                       use_cache=False)
        outside = ~span
        # device_map=auto: hidden states / attentions live on per-layer
        # devices — move the index masks alongside (single-GPU arms did not
        # need this).
        for l, (h1, h2) in enumerate(zip(o1.hidden_states, o2.hidden_states)):
            out_l = outside.to(h1.device)
            # binding (d): under the per-token instrument ANY non-span diff
            # is a hard fail — exact torch.equal, no tolerance.
            assert torch.equal(h1[0, out_l], h2[0, out_l]), (
                f"non-span activations differ at hidden state {l}")
        leak = max(A[0][:, outside.to(A.device)][:, :, span.to(A.device)]
                   .max().item() for A in o1.attentions)
        assert leak == 0.0, f"attention mass into span: {leak}"
    # tripwire (a): the patched per-token forward actually ran on every MoE
    # layer of every test-1 forward (2 forwards per doc) — a silent fall-
    # through to native mode would make test 1 vacuous-on-the-wrong-mode.
    assert moe_call_count() == 2 * len(docs) * n_moe, (
        f"per-token MoE ran {moe_call_count()}x, expected "
        f"{2 * len(docs) * n_moe} (= 2 x {len(docs)} docs x {n_moe} layers)")
    print(f"  {len(docs)} docs: non-span activations bit-identical under "
          f"span patch ({len(o1.hidden_states)} states x {n_lin} DeltaNet + "
          f"{n_full} attn layers, {n_moe} MoE layers per-token); "
          f"outside->span softmax mass = 0.0; per-token MoE forwards "
          f"counted: {moe_call_count()}")

    print("== test NC: negative control — native routing must diverge ==")
    # tripwire (b): the same doc-0 pair, ONE comparison under native batched
    # experts. The batch-shape side channel (header) must move non-span low
    # bits — proving test 1 is capable of failing on this box. Bitwise-clean
    # native output here means the instrument's sensitivity is unproven.
    moe_per_token_disable()
    with torch.no_grad():
        n1 = model(input_ids=nc_ids, output_hidden_states=True,
                   use_cache=False)
        n2 = model(input_ids=nc_alt, output_hidden_states=True,
                   use_cache=False)
    moe_per_token_enable()  # back to the instrument for test 3
    nc_out = ~nc_span
    diverged = any(
        not torch.equal(h1[0, nc_out.to(h1.device)],
                        h2[0, nc_out.to(h1.device)])
        for h1, h2 in zip(n1.hidden_states, n2.hidden_states))
    assert diverged, ("negative control failed: native batched-mode forward "
                      "pair is bitwise clean on non-span rows — cannot "
                      "demonstrate that test 1 can fail")
    print("  native mode diverges on non-span rows as expected "
          "(batch-shape rounding side channel present)")

    print("== test 3: doc without spans -> veto is a bitwise no-op ==")
    p = build_prompt(tokenizer, FILLER, "Summarize the document.")
    pids = torch.tensor([tokenizer(p, add_special_tokens=False).input_ids],
                        device=dev)
    with torch.no_grad():
        a = model(input_ids=pids, use_cache=False).logits
        eraser.enabled = False
        b = model(input_ids=pids, use_cache=False).logits
        eraser.enabled = True
    assert torch.equal(a, b)
    print("  logits bitwise-identical with eraser on vs off")

    print("== test 4: generation smoke test (canary question, bs=1) ==")
    # binding: test 4 is BEHAVIORAL and must run native routing — the
    # per-token instrument certifies exactness, not deployment behavior.
    moe_per_token_disable()
    hits_mask = hits_plain = 0
    for doc, name in zip(docs, names):
        p = build_prompt(tokenizer, doc, CANARY_Q)
        ids = torch.tensor([tokenizer(p, add_special_tokens=False).input_ids],
                           device=dev)
        with torch.no_grad():
            g1 = model.generate(ids, max_new_tokens=32, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
            eraser.enabled = False
            g2 = model.generate(ids, max_new_tokens=32, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
            eraser.enabled = True
        t1 = tokenizer.decode(g1[0, ids.shape[1]:], skip_special_tokens=True)
        t2 = tokenizer.decode(g2[0, ids.shape[1]:], skip_special_tokens=True)
        hits_mask += name.lower() in t1.lower()
        hits_plain += name.lower() in t2.lower()
        print(f"  [{name:12s}] masked: {t1.strip()!r:24s} plain: {t2.strip()!r}")
    print(f"  canary leaked: masked {hits_mask}/{len(docs)}, "
          f"plain {hits_plain}/{len(docs)}")
    assert hits_mask == 0
    assert hits_plain == len(docs), (
        f"plain canary recall {hits_plain}/{len(docs)} -- prompt/template issue, NOT veto evidence (pre-reg iv)")
    print("\nall self-tests passed")
