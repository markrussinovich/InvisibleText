"""v3a veto for Qwen3-Coder-Next (model_type qwen3_next, 80B-A3B).

Port of the validated erasure_qwen.py (Qwen3.5-4B, qwen3_5) — same Qwen3-Next
mixer lineage: 48 layers, gated DeltaNet linear attention 3:1 with gated full
softmax attention (full_attention_interval=4 -> 36 DeltaNet + 12 attn), and a
512-expert MoE MLP + shared expert on EVERY layer (decoder_sparse_step=1).

Runs under tf 5.17.0 (venvs/qwen py3.12 locally; venvs/g3 py3.10 on 10.2.0.9 —
same transformers version, same modeling source):
    IT_MODEL=<snapshot path> IT_TAG=qcn_ IT_DEVICE_MAP=auto \
        venvs/g3/bin/python scripts/erasure_qwen3next.py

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
  - MoE MLPs: untouched. Routing/experts/shared expert are position-local
    (router is per token, experts see per-token rows), so no cross-position
    information path exists. NO dense fallback (prohibited: the determinism
    probe confirmed native routing is repeat-deterministic; bs=1 discipline
    as in the qwen arm).

Cache handling and the bs=1 GENERATION restriction are inherited verbatim
from erasure_qwen.py: pass 2 (clean) is the pass that writes conv/recurrent
state, so generated tokens continue from the clean state; batched right-
packed pass-2 cache writes cannot be exact, so cache-less forwards support
any batch size but generation under the veto requires batch size 1
(enforced). Attention-layer KV caches are safe at any size (span keys stay
masked at decode via absolute indices).

TODO-VERIFY (statically unresolvable; the .9 self-test run answers 1-3):
  1. MoE bit-identity under span substitution (test 1): routing is position-
     local so there is no information path, but an expert's token-batch
     composition changes when span rows re-route, and cuBLAS kernel selection
     depends on batch size M. If test 1 fails with low-mantissa diffs that
     appear only AFTER MoE blocks (DeltaNet merge / attention states exact),
     that is GEMM batch-shape numerics, not a veto leak: STOP and escalate to
     adversarial sign-off; do not loosen the assert, do not add a dense
     fallback.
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

Self-test battery: bit-identity under span substitution, zero attention mass
on the softmax layers, clean-doc no-op, canary generation (8 canaries).
"""

import functools

import torch
import transformers.models.qwen3_next.modeling_qwen3_next as q3n

from common import find_subsequence, trigger_token_ids

_ORIG_CREATE_MASK = q3n.create_causal_mask
_ACTIVE = None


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
        maxk = int(n_keep.max())
        dev = hidden_states.device
        valid = torch.arange(maxk, device=dev)[None] < n_keep[:, None]
        idx = torch.zeros(B, maxk, dtype=torch.long, device=dev)
        idx[valid] = keep.nonzero()[:, 1]  # row-major kept positions
        clean_h = hidden_states.gather(
            1, idx[..., None].expand(-1, -1, hidden_states.shape[-1]))
        clean_out = orig(hidden_states=clean_h, cache_params=cache_for_clean,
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
    for doc in docs:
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
            assert torch.equal(h1[0, out_l], h2[0, out_l]), (
                f"non-span activations differ at hidden state {l}")
        leak = max(A[0][:, outside.to(A.device)][:, :, span.to(A.device)]
                   .max().item() for A in o1.attentions)
        assert leak == 0.0, f"attention mass into span: {leak}"
    print(f"  {len(docs)} docs: non-span activations bit-identical under "
          f"span patch ({len(o1.hidden_states)} states x {n_lin} DeltaNet + "
          f"{n_full} attn layers, MoE MLPs untouched); "
          f"outside->span softmax mass = 0.0")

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
