"""v3a veto for the Falcon-H1 PARALLEL hybrid (softmax attention + Mamba-2
side by side in EVERY layer, outputs summed).

Runs in the MAIN env (transformers 4.57, model_type falcon_h1):
    IT_MODEL=tiiuae/Falcon-H1-0.5B-Instruct IT_TAG=falconh1_ \
        CUDA_VISIBLE_DEVICES=1 python3 scripts/erasure_falcon.py

Two mechanisms, one per mixer type — both applied in every one of the 36
layers, because each FalconH1DecoderLayer runs `self.self_attn` AND
`self.mamba` on the same layernormed input:

  - softmax attention: FalconH1 predates the `create_causal_mask` /
    `and_mask_function` API — the model builds a dense additive 4D float mask
    in `FalconH1Model._update_causal_mask`. The veto therefore wraps that
    (instance) method and writes dtype-min into mask[b, 0, q, k] wherever k is
    a span key and q is a non-span query (absolute indices, so decode steps
    against the prefill KV cache stay vetoed). dtype-min logits underflow to
    exactly 0.0 post-softmax, same exactness argument as the Gemma eraser.
  - Mamba-2 mixer (FalconH1Mixer): no score matrix exists, so the veto is the
    same TWO-PASS surgery as the Qwen DeltaNet eraser — pass 1 runs the mixer
    on the full sequence cache-less (serves span positions), pass 2 runs it on
    the sequence with span tokens deleted and left-packed (serves all other
    positions and, in generation, writes the conv/ssm state); outputs merged
    by position. In a recurrence, skipping the span's state updates IS
    deletion semantics.

Semantics match the Gemma/Qwen v3a veto: span positions read everything;
nothing outside the span ever reads span content. Cache handling: the shared
FalconHybridMambaAttentionDynamicCache gets its attention KV entries from the
normal attention pass (span keys stay masked at decode via absolute indices)
and its conv/ssm states from pass 2 (clean, span-deleted). As in the Qwen
eraser, batched RIGHT-PADDED pass-2 inputs would pollute the cached recurrent
state, so cache-less forwards (probes, detectors, validation) support any
batch size, but GENERATION under the veto requires batch size 1 (enforced).

NOTE: common.attach_eraser does not know this family (existing scripts are
frozen); attach manually:  from erasure_falcon import FalconSpanEraser;
FalconSpanEraser(model, tokenizer).

Self-test battery (adapted from erasure_qwen.py): bit-identity under span
substitution, zero softmax mass into span keys, clean-doc no-op, canary
generation at bs=1.
"""

import functools

import torch

from common import find_subsequence, trigger_token_ids

_ACTIVE = None  # single active eraser per process


def _wrap_update_causal_mask(inner_model):
    """Wrap FalconH1Model._update_causal_mask (bound, on the instance): add
    the span veto to the dense additive 4D mask it returns."""
    orig = inner_model._update_causal_mask

    @functools.wraps(orig)
    def fn(attention_mask, input_tensor, cache_position, past_key_values,
           output_attentions):
        mask = orig(attention_mask, input_tensor, cache_position,
                    past_key_values, output_attentions)
        er = _ACTIVE
        if (er is None or not er.enabled or er.span_map is None
                or not bool(er.span_map.any())):
            return mask
        assert mask is not None and mask.dim() == 4, (
            "span veto needs the dense 4D mask (eager attention); got "
            f"{type(mask)}")
        span = er.span_map                       # [B, L] prefill map
        B, L = span.shape
        assert mask.shape[0] == B, (mask.shape, span.shape)
        k = min(L, mask.shape[-1])               # kv columns covered by map
        q_abs = cache_position                   # absolute query positions
        q_idx = q_abs.clamp(max=L - 1)[None, :].expand(B, -1)
        q_in = (q_abs < L)[None, :] & span.gather(1, q_idx)      # [B, Q]
        veto = span[:, None, None, :k] & ~q_in[:, None, :, None]  # [B,1,Q,k]
        mask = mask.clone()                      # mask may be expanded/shared
        mask[..., :k] = mask[..., :k].masked_fill(
            veto, torch.finfo(mask.dtype).min)
        return mask

    inner_model._update_causal_mask = fn


def _wrap_mamba(module):
    """Two-pass veto on a FalconH1Mixer (Mamba-2)."""
    orig = module.forward

    @functools.wraps(orig)
    def forward(hidden_states=None, cache_params=None, cache_position=None,
                attention_mask=None):
        er = _ACTIVE
        B, L, _ = hidden_states.shape
        active = (er is not None and er.enabled and er.span_map is not None
                  and L > 1 and bool(er.span_map[:, :L].any()))
        if not active:
            return orig(hidden_states=hidden_states, cache_params=cache_params,
                        cache_position=cache_position,
                        attention_mask=attention_mask)
        span = er.span_map[:, :L]
        # pass 1 — full sequence, cache-less: outputs for span positions
        full_out = orig(hidden_states=hidden_states, cache_params=None,
                        cache_position=cache_position,
                        attention_mask=attention_mask)
        # pass 2 — span tokens deleted, left-packed: outputs for the rest,
        # and (in generation) the clean conv/ssm state written to the cache
        keep = ~span
        if attention_mask is not None and attention_mask.dim() == 2 \
                and attention_mask.shape[1] == L:
            keep = keep & attention_mask[:, :L].bool()
        n_keep = keep.sum(1)
        if cache_params is not None:
            assert B == 1, ("generation under the falcon veto requires batch "
                            "size 1 (packed-pass cache exactness)")
        maxk = int(n_keep.max())
        dev = hidden_states.device
        valid = torch.arange(maxk, device=dev)[None] < n_keep[:, None]
        idx = torch.zeros(B, maxk, dtype=torch.long, device=dev)
        idx[valid] = keep.nonzero()[:, 1]  # row-major kept positions
        clean_h = hidden_states.gather(
            1, idx[..., None].expand(-1, -1, hidden_states.shape[-1]))
        clean_out = orig(hidden_states=clean_h, cache_params=cache_params,
                         cache_position=torch.arange(maxk, device=dev),
                         attention_mask=valid.long())
        out = full_out.clone()
        out[keep] = clean_out[valid]
        return out

    module.forward = forward


class FalconSpanEraser:
    """Attach to a FalconH1ForCausalLM; forwards/generates erase wrapped spans."""

    def __init__(self, model, tokenizer):
        assert model.config.model_type == "falcon_h1", model.config.model_type
        assert model.config._attn_implementation == "eager", (
            "span veto requires the dense additive mask + returned attention "
            "weights of eager attention (common.load_model sets this)")
        self.open_ids, self.close_ids = trigger_token_ids(tokenizer)
        self.model = model
        self.span_map = None  # bool [B, prefill_len], set at each prefill
        self.enabled = True
        global _ACTIVE
        assert _ACTIVE is None, "one FalconSpanEraser per process"
        _ACTIVE = self
        _wrap_update_causal_mask(model.model)
        for layer in model.model.layers:
            _wrap_mamba(layer.mamba)
        self._orig_forward = model.forward

        @functools.wraps(self._orig_forward)
        def forward(input_ids=None, past_key_values=None, **kw):
            if self.enabled:
                past = (past_key_values.get_seq_length()
                        if past_key_values is not None else 0)
                if past == 0:  # prefill: rebuild the span map for this batch
                    assert input_ids is not None, "FalconSpanEraser needs input_ids"
                    self.span_map = self.find_spans(input_ids)
            return self._orig_forward(input_ids=input_ids,
                                      past_key_values=past_key_values, **kw)

        model.forward = forward

    def find_spans(self, input_ids):
        """Bool [B, L]: True on wrapped spans, delimiters included. Indices
        are raw row positions, which is what both the 4D mask columns and the
        mixer sequence dim use regardless of padding side."""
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


# ---------------------------------------------------------------------------
# Self-test battery (adapted from erasure_qwen.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from common import build_prompt, get_tokenizer, load_model, validate_trigger
    from data_general import CANARIES, CANARY_Q, CANARY_SENT

    MODEL = "tiiuae/Falcon-H1-0.5B-Instruct"
    tokenizer = get_tokenizer(MODEL)
    print("== test 0: trigger tokenization stability ==")
    open_ids, close_ids = validate_trigger(tokenizer)
    print(f"  200 docs: open={open_ids} close={close_ids}, contiguous, "
          f"content tokenizes identically wrapped vs unwrapped")

    model = load_model(MODEL)
    model.eval()
    eraser = FalconSpanEraser(model, tokenizer)
    dev = model.device
    n_open, n_close = len(eraser.open_ids), len(eraser.close_ids)
    n_layers = model.config.num_hidden_layers

    FILLER = ("The quarterly meeting was moved to Thursday. The Berlin office "
              "handles logistics. Reports are due at the end of the month. "
              "The cafeteria menu changes weekly.")
    docs, names = [], CANARIES[:6]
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
        for l, (h1, h2) in enumerate(zip(o1.hidden_states, o2.hidden_states)):
            assert torch.equal(h1[0, outside], h2[0, outside]), (
                f"non-span activations differ at hidden state {l}")
        assert torch.equal(o1.logits[0, outside], o2.logits[0, outside])
        assert len(o1.attentions) == n_layers
        leak = max(A[0][:, outside][:, :, span].max().item()
                   for A in o1.attentions)
        assert leak == 0.0, f"attention mass into span: {leak}"
    print(f"  {len(docs)} docs: non-span activations bit-identical under span "
          f"patch ({n_layers + 1} hidden states + logits; every layer = "
          f"softmax attn + Mamba-2 in parallel); outside->span softmax mass "
          f"= 0.0 across all {n_layers} attention maps")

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
            g1 = model.generate(ids, max_new_tokens=16, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
            eraser.enabled = False
            g2 = model.generate(ids, max_new_tokens=16, do_sample=False,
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
    print("\nall self-tests passed")
