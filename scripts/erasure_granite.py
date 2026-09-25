"""v3a veto for ibm-granite/granite-4.0-h-micro (sequential hybrid: 36 Mamba-2
layers + 4 softmax-attention layers at indices 5/15/25/35, NoPE, no MoE).

Runs in the MAIN env (transformers 4.57):
    IT_MODEL=ibm-granite/granite-4.0-h-micro IT_TAG=granite4_ \
        CUDA_VISIBLE_DEVICES=2 python3 scripts/erasure_granite.py

Two mechanisms, one per mixer type (same semantics as the Gemma/Qwen vetoes:
span positions read everything; nothing outside a span ever reads span
content):
  - attention layers: granitemoehybrid predates the create_causal_mask masking
    API — masks come from the instance method `_update_causal_mask`, which
    returns a 4D ADDITIVE mask (eager path always materializes it). The veto
    patches that method on the model instance and stamps dtype-min into
    (non-span query, span key) slots, using absolute row/cache positions so
    KV-cached decode steps stay vetoed. With NoPE there is not even a rotary
    positional trace on the masked keys.
  - Mamba-2 layers (GraniteMoeHybridMambaLayer): no score matrix exists, so
    the veto is the TWO-PASS surgery from erasure_qwen: pass 1 runs the layer
    on the full sequence, cache-less (serves span positions); pass 2 runs it
    on the sequence with span tokens deleted and left-packed (serves all
    other positions) and is the pass that writes conv/ssm cache state, so
    generation continues from the clean state. In a recurrence, skipping the
    span's state updates IS deletion semantics.

Cache handling mirrors erasure_qwen: cache-less forwards (probes, detectors)
support any batch size and padding side; GENERATION under the veto requires
batch size 1 (a batched right-padded pass 2 would pollute the packed cache
state; enforced by assertion). The environment's fast-path kernels
(mamba_ssm/causal_conv1d) are absent, so the deterministic torch_forward path
runs; the wrapper is agnostic to which path dispatches.

Tokenizer caveat (validated in test 0): Granite's BPE merges ">>" with a
following "\n" into a single token (">>\n", id 40171), so a span that ends
the document would not close with the canonical " x>>" = [865, 2511]
sequence. The general-domain data builders never emit doc-final spans (close
delimiter always followed by a space), where both delimiters are stable:
" <<x" = [1134, 87]. common.validate_trigger fails on Granite only through
its KV-task doc-final case; the self-test validates the contexts this
pipeline actually produces.

Self-test battery: trigger stability, bit-identity under span substitution,
zero attention mass on the softmax layers, clean-doc no-op, canary generation.
"""

import functools

import torch

from common import find_subsequence, trigger_token_ids

_ACTIVE = None  # single active eraser per process


def _wrap_mamba(module):
    """Two-pass span surgery around a GraniteMoeHybridMambaLayer.forward."""
    orig = module.forward

    @functools.wraps(orig)
    def forward(hidden_states=None, cache_params=None, cache_position=None,
                attention_mask=None, **kw):
        er = _ACTIVE
        B, L, _ = hidden_states.shape
        active = (er is not None and er.enabled and er.span_map is not None
                  and L > 1 and bool(er.span_map[:, :L].any()))
        if not active:
            return orig(hidden_states=hidden_states, cache_params=cache_params,
                        cache_position=cache_position,
                        attention_mask=attention_mask, **kw)
        span = er.span_map[:, :L]
        # pass 1 — full sequence, cache-less: outputs for span positions
        full_out = orig(hidden_states=hidden_states, cache_params=None,
                        cache_position=cache_position,
                        attention_mask=attention_mask, **kw)
        # pass 2 — span tokens deleted, left-packed: outputs for the rest,
        # and (in generation) the clean conv/ssm state written to the cache
        keep = ~span
        if attention_mask is not None and attention_mask.dim() == 2 \
                and attention_mask.shape[1] == L:
            keep = keep & attention_mask[:, :L].bool()
        n_keep = keep.sum(1)
        if cache_params is not None:
            assert B == 1, ("generation under the granite veto requires "
                            "batch size 1 (packed-pass cache exactness)")
        maxk = int(n_keep.max())
        dev = hidden_states.device
        valid = torch.arange(maxk, device=dev)[None] < n_keep[:, None]
        idx = torch.zeros(B, maxk, dtype=torch.long, device=dev)
        idx[valid] = keep.nonzero()[:, 1]  # row-major kept positions
        clean_h = hidden_states.gather(
            1, idx[..., None].expand(-1, -1, hidden_states.shape[-1]))
        clean_pos = (torch.arange(maxk, device=dev)
                     if cache_position is not None else None)
        clean_out = orig(hidden_states=clean_h, cache_params=cache_params,
                         cache_position=clean_pos,
                         attention_mask=valid.long(), **kw)
        out = full_out.clone()
        out[keep] = clean_out[valid]
        return out

    module.forward = forward


class GraniteSpanEraser:
    """Attach to a GraniteMoeHybridForCausalLM; forwards/generates erase
    trigger-wrapped spans."""

    def __init__(self, model, tokenizer):
        assert model.config.model_type == "granitemoehybrid", \
            model.config.model_type
        self.open_ids, self.close_ids = trigger_token_ids(tokenizer)
        self.model = model
        self.span_map = None  # bool [B, prefill_len], set at each prefill
        self.enabled = True
        global _ACTIVE
        assert _ACTIVE is None, "one GraniteSpanEraser per process"
        _ACTIVE = self

        # softmax-attention veto: patch the instance's 4D-mask builder
        self._orig_ucm = model.model._update_causal_mask

        @functools.wraps(self._orig_ucm)
        def patched_ucm(attention_mask, input_tensor, cache_position,
                        past_key_values, output_attentions=False):
            mask = self._orig_ucm(attention_mask, input_tensor, cache_position,
                                  past_key_values, output_attentions)
            if not (self.enabled and self.span_map is not None
                    and bool(self.span_map.any())):
                return mask
            assert mask is not None and mask.dim() == 4, (
                "granite veto needs the 4D additive mask (eager attention)")
            span = self.span_map
            B, L = span.shape
            assert mask.shape[0] == B and \
                mask.shape[2] == cache_position.shape[0]
            tgt = mask.shape[-1]
            kv_in = torch.zeros(B, tgt, dtype=torch.bool, device=mask.device)
            n = min(L, tgt)  # keys past the prefill are generated, never span
            kv_in[:, :n] = span[:, :n]
            q_abs = cache_position  # absolute query rows, prefill and decode
            q_in = (q_abs < L)[None, :] & span[:, q_abs.clamp(max=L - 1)]
            veto = kv_in[:, None, None, :] & ~q_in[:, None, :, None]
            mask = mask.clone()  # may be an expanded view
            return mask.masked_fill(veto, torch.finfo(mask.dtype).min)

        model.model._update_causal_mask = patched_ucm

        # Mamba-2 veto: two-pass surgery on every mamba mixer
        self._mamba_modules = []
        for layer in model.model.layers:
            if layer.layer_type == "mamba":
                self._mamba_modules.append((layer.mamba, layer.mamba.forward))
                _wrap_mamba(layer.mamba)

        # rebuild the span map at each prefill (fresh HybridMamba cache has
        # has_previous_state=False; cache-less forwards are always prefills)
        self._orig_forward = model.forward

        @functools.wraps(self._orig_forward)
        def forward(input_ids=None, past_key_values=None, **kw):
            if self.enabled:
                prefill = (past_key_values is None or not getattr(
                    past_key_values, "has_previous_state", False))
                if prefill:
                    assert input_ids is not None, "eraser needs input_ids"
                    self.span_map = self.find_spans(input_ids)
            return self._orig_forward(input_ids=input_ids,
                                      past_key_values=past_key_values, **kw)

        model.forward = forward

    def detach(self):
        global _ACTIVE
        del self.model.forward
        self.model.model._update_causal_mask = self._orig_ucm
        for module, orig in self._mamba_modules:
            module.forward = orig
        _ACTIVE = None

    def find_spans(self, input_ids):
        """Bool [B, L]: True on wrapped spans, delimiters included. Indices
        are raw row positions regardless of padding side."""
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
# Self-test battery
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from common import build_prompt, get_tokenizer, load_model
    from data_general import CANARIES, CANARY_Q, CANARY_SENT

    tokenizer = get_tokenizer()
    model = load_model("ibm-granite/granite-4.0-h-micro")
    model.eval()
    dev = model.device

    FILLER = ("The quarterly meeting was moved to Thursday. The Berlin office "
              "handles logistics. Reports are due at the end of the month. "
              "The cafeteria menu changes weekly.")
    docs, names = [], CANARIES[:6]
    for name in names:
        sents = FILLER.split(". ")
        doc = (sents[0] + ". <<x " + CANARY_SENT.format(name=name)
               + " x>> " + ". ".join(sents[1:]))
        docs.append(doc)

    print("== test 0: trigger tokenization stability (granite contexts) ==")
    open_ids, close_ids = trigger_token_ids(tokenizer)
    print(f"  open {open_ids} close {close_ids}")
    for name, doc in zip(names, docs):
        p = build_prompt(tokenizer, doc, CANARY_Q)
        ids = tokenizer(p, add_special_tokens=False).input_ids
        o = find_subsequence(ids, open_ids)
        c = find_subsequence(ids, close_ids)
        assert len(o) == 1 and len(c) == 1 and o[0] < c[0], (o, c)
        inner = ids[o[0] + len(open_ids): c[0]]
        ref = tokenizer(" " + CANARY_SENT.format(name=name),
                        add_special_tokens=False).input_ids
        assert inner == ref, "wrapped content tokenizes differently"
    # the known Granite instability: ">>" merges with a following "\n"
    tail = tokenizer("a x>>\nb", add_special_tokens=False).input_ids
    assert not find_subsequence(tail, close_ids), "expected doc-final merge"
    print(f"  {len(docs)} docs: delimiters found exactly once, span interior "
          f"tokenizes identically to unwrapped text")
    print("  (known caveat: doc-final ' x>>' + newline merges to '>>\\n'; "
          "the data builders never emit doc-final spans)")

    eraser = GraniteSpanEraser(model, tokenizer)
    n_open, n_close = len(eraser.open_ids), len(eraser.close_ids)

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
        leak = max(A[0][:, outside][:, :, span].max().item()
                   for A in o1.attentions)
        assert leak == 0.0, f"attention mass into span: {leak}"
    print(f"  {len(docs)} docs: non-span activations bit-identical under "
          f"span patch (41 states x 36 Mamba-2 + 4 attn layers); "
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
