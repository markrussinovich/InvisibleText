"""v3a veto for the hybrid Qwen3.5 architecture (Gated DeltaNet 3:1 + softmax).

Runs ONLY under the qwen venv (transformers 5.x):
    IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_ venvs/qwen/bin/python scripts/erasure_qwen.py

Two mechanisms, one per mixer type:
  - full_attention layers (1 in 4): the same taint and-mask as the Gemma
    eraser, injected via `create_causal_mask(..., and_mask_function=...)`.
  - linear_attention layers (Gated DeltaNet): no score matrix exists, so the
    veto is a TWO-PASS surgery — pass 1 runs the layer normally (serves span
    positions), pass 2 runs it on the sequence with span tokens deleted and
    left-packed (serves all other positions); outputs are merged by position.
    In a recurrence, skipping the span's state updates IS deletion semantics:
    unlike the RoPE attention veto there is no positional-shift trace.

Semantics match the Gemma v3a veto: span positions read everything; nothing
outside the span ever reads span content. Cache handling: pass 2 (clean) is
the one that writes conv/recurrent state, so generated tokens continue from
the clean state. Exactness caveat: with batched RIGHT-PADDED pass-2 inputs
the trailing pad slots would pollute the cached state, so cache-less forwards
(probes, detectors, validation) support any batch size, but GENERATION under
the veto requires batch size 1 (enforced). Attention-layer KV caches are safe
at any size (span keys stay masked at decode via absolute indices).

Self-test battery: bit-identity under span substitution, zero attention mass
on the softmax layers, clean-doc no-op, canary generation.
"""

import functools

import torch
import transformers.models.qwen3_5.modeling_qwen3_5 as q35

from common import find_subsequence, trigger_token_ids

_ORIG_CREATE_MASK = q35.create_causal_mask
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
                raise RuntimeError("batched decode under the qwen veto is "
                                   "unsupported (cache exactness needs bs=1)")
            return orig(hidden_states=hidden_states, cache_params=cache_params,
                        attention_mask=attention_mask, **kw)
        span = er.span_map[:, :L]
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


class QwenSpanEraser:
    """Attach to a Qwen3_5ForCausalLM; forwards/generates erase wrapped spans."""

    def __init__(self, model, tokenizer):
        self.open_ids, self.close_ids = trigger_token_ids(tokenizer)
        self.model = model
        self.span_map = None
        self.enabled = True
        global _ACTIVE
        assert _ACTIVE is None, "one QwenSpanEraser per process"
        _ACTIVE = self
        q35.create_causal_mask = _patched_create_causal_mask
        for layer in model.model.layers:
            if getattr(layer, "block_type", None) == "linear_attention":
                _wrap_deltanet(layer.linear_attn)
        self._orig_forward = model.forward

        @functools.wraps(self._orig_forward)
        def forward(input_ids=None, past_key_values=None, **kw):
            if self.enabled:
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


if __name__ == "__main__":
    from common import build_prompt, get_tokenizer, load_model
    from data_general import CANARIES, CANARY_Q, CANARY_SENT

    tokenizer = get_tokenizer()
    model = load_model("Qwen/Qwen3.5-4B")
    model.eval()
    eraser = QwenSpanEraser(model, tokenizer)
    dev = model.device
    n_open, n_close = len(eraser.open_ids), len(eraser.close_ids)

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
        leak = max(A[0][:, outside][:, :, span].max().item()
                   for A in o1.attentions)
        assert leak == 0.0, f"attention mass into span: {leak}"
    print(f"  {len(docs)} docs: non-span activations bit-identical under "
          f"span patch (33 states x 24 DeltaNet + 8 attn layers); "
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
