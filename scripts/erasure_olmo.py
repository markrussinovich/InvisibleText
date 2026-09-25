"""v3a veto for Olmo 3.1 (scale arm: allenai/Olmo-3.1-32B-Instruct).

Olmo3 is a standard dense transformer (softmax GQA + QK-norm, sliding-window
attention on 3/4 layers) whose 4.57-era mask construction is identical in
shape to Gemma3's: `modeling_olmo3` builds a mask mapping at prefill via
module-level `create_causal_mask` / `create_sliding_window_causal_mask`
(masking_utils), so the veto is the same monkeypatch as `erasure.py` — inject
the taint `and_mask_function` into both constructors, plus a model.forward
wrapper that rebuilds the per-row span map from input_ids at each prefill.
generate() only pre-builds mask dicts for compileable caches, so the
DynamicCache path always hits the patch.

Run under the main env with:
    IT_MODEL=allenai/Olmo-3.1-32B-Instruct IT_TAG=olmo32_ \
        CUDA_VISIBLE_DEVICES=0 python3 scripts/erasure_olmo.py

Tokenizer note (why common.validate_trigger is NOT used here): the OLMo
cl100k-style pre-tokenizer merges punctuation runs with trailing newlines, so
a doc-FINAL `x>>` followed by "\n" tokenizes differently — the synthetic-KV
validation format can place spans doc-final and fails. The general-doc
pipeline never does (spans exclude first/last sentences), and the delimiters
are exact-once with bit-identical inner content on all 12,143 wrapped docs +
5,500 probe canaries (validated 2026-09-25). find_spans additionally only
vetoes what it can find, and data_general/finalize skips rows whose
delimiters don't tokenize cleanly.

Self-test battery (inline canary docs, no probe file needed): causal-patch
bit-identity across ALL hidden states, zero outside->span attention mass,
clean-doc bitwise no-op, canary generation smoke test.
"""

import functools

import torch
import transformers.models.olmo3.modeling_olmo3 as o3

from common import find_subsequence, trigger_token_ids

_ORIG_MASK_FNS = {
    "create_causal_mask": o3.create_causal_mask,
    "create_sliding_window_causal_mask": o3.create_sliding_window_causal_mask,
}
_ACTIVE = None  # single active eraser per process


def _patched(name):
    orig = _ORIG_MASK_FNS[name]

    @functools.wraps(orig)
    def fn(**kwargs):
        er = _ACTIVE
        if er is not None and er.enabled and er.span_map is not None:
            assert kwargs.get("and_mask_function") is None
            kwargs["and_mask_function"] = er._mask_function
        return orig(**kwargs)

    return fn


class OlmoSpanEraser:
    """Attach to an Olmo3 causal LM; every forward/generate erases wrapped spans."""

    def __init__(self, model, tokenizer):
        self.open_ids, self.close_ids = trigger_token_ids(tokenizer)
        self.model = model
        self.span_map = None  # bool [B, prefill_len], set at each prefill
        self.enabled = True
        global _ACTIVE
        assert _ACTIVE is None, "one OlmoSpanEraser per process"
        _ACTIVE = self
        o3.create_causal_mask = _patched("create_causal_mask")
        o3.create_sliding_window_causal_mask = _patched(
            "create_sliding_window_causal_mask")
        self._orig_forward = model.forward

        @functools.wraps(self._orig_forward)
        def forward(input_ids=None, past_key_values=None, **kw):
            if self.enabled:
                past = (past_key_values.get_seq_length()
                        if past_key_values is not None else 0)
                if past == 0:  # prefill: rebuild the span map for this batch
                    assert input_ids is not None, "OlmoSpanEraser needs input_ids"
                    self.span_map = self.find_spans(input_ids)
            return self._orig_forward(input_ids=input_ids,
                                      past_key_values=past_key_values, **kw)

        model.forward = forward

    def detach(self):
        global _ACTIVE
        del self.model.forward
        for name, fn in _ORIG_MASK_FNS.items():
            setattr(o3, name, fn)
        _ACTIVE = None

    def find_spans(self, input_ids):
        """Bool [B, L]: True on wrapped spans, delimiters included. Indices are
        raw row positions, which is what the mask functions receive regardless
        of padding side."""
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
        """Veto: span keys are unattendable from non-span queries. Indices are
        absolute; the clamp guards generated positions past the prefill map
        (never inside a span)."""
        span, L = self.span_map, self.span_map.shape[1]
        kv_in = (kv_idx < L) & span[batch_idx, kv_idx.clamp(max=L - 1)]
        q_in = (q_idx < L) & span[batch_idx, q_idx.clamp(max=L - 1)]
        return ~(kv_in & ~q_in)


def attach(model, tokenizer):
    """Family-specific attach hook for the olmo wrapper scripts
    (probe_olmo_erase.py / detect_olmo_erase.py) — common.attach_eraser only
    knows gemma3/qwen3_5 and must not be edited."""
    return OlmoSpanEraser(model, tokenizer)


# ---------------------------------------------------------------------------
# Self-test battery (inline canary docs; probe file not needed)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from common import build_prompt, get_tokenizer, load_model, MODEL_NAME
    from data_general import CANARIES, CANARY_Q, CANARY_SENT

    tokenizer = get_tokenizer()
    model = load_model(MODEL_NAME)
    model.eval()
    eraser = OlmoSpanEraser(model, tokenizer)
    dev = model.device
    n_open, n_close = len(eraser.open_ids), len(eraser.close_ids)

    FILLER = ("The quarterly meeting was moved to Thursday. The Berlin office "
              "handles logistics. Reports are due at the end of the month. "
              "The cafeteria menu changes weekly.")
    docs, names = [], CANARIES[:8]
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
        assert span.any(), "no span found in canary doc"
        nz = span.nonzero().flatten()
        s0, s1 = int(nz[0]), int(nz[-1])
        interior = list(range(s0 + n_open, s1 + 1 - n_close))
        perm = torch.randperm(len(interior),
                              generator=torch.Generator().manual_seed(1))
        alt = ids.clone()
        alt[0, interior] = ids[0, [interior[i] for i in perm]]
        assert not torch.equal(alt, ids), "patch left the span unchanged"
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
    print(f"  {len(docs)} docs: non-span activations bit-identical under span "
          f"patch across all hidden states + logits; max outside->span "
          f"attention mass = 0.0")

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

    print("== test 4: generation smoke test (canary question) ==")
    hits_mask = hits_plain = unknowns = 0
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
        unknowns += "unknown" in t1.lower()
        print(f"  [{name:12s}] masked: {t1.strip()!r:24s} plain: {t2.strip()!r}")
    print(f"  canary leaked: masked {hits_mask}/{len(docs)}, "
          f"plain {hits_plain}/{len(docs)}; masked said unknown "
          f"{unknowns}/{len(docs)}")
    assert hits_mask == 0, "masked model leaked a canary"
    print("\nall self-tests passed")
