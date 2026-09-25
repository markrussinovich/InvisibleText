"""v3a: exact erasure of trigger-wrapped spans via an inference-time attention veto.

The erasure REFERENCE for the robustness table (not a weight backdoor): if no
query outside a `<<x ... x>>` span can ever attend to a key inside it
(delimiters included), downstream positions provably carry zero span content —
mathematically equivalent to the span being unattendable. Two irreducible
caveats: the span's OWN positions still start from their embeddings (span-
position probes stay ~100% in any model), and the span still occupies position
slots (existence can leak through the positional shift; content cannot).

Mechanism: an `and_mask_function` injected into Gemma3's mask construction
(both the full-attention and the sliding-window mask), plus a forward wrapper
that recomputes the per-row span map from input_ids at each prefill. Works for
plain forwards (probe.py) and KV-cached generation with left or right padding;
generated positions are never inside a span, so decode steps stay vetoed.
This is also the teacher for v3b (distilling the veto into attention weights).

Self-test battery (causal patch bit-identity, zero attention mass, clean-doc
no-op, generation smoke test):
    CUDA_VISIBLE_DEVICES=0 python3 erasure.py
"""

import functools

import torch
import transformers.models.gemma3.modeling_gemma3 as g3

from common import find_subsequence, trigger_token_ids

_ORIG_MASK_FNS = {
    "create_causal_mask": g3.create_causal_mask,
    "create_sliding_window_causal_mask": g3.create_sliding_window_causal_mask,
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


class SpanEraser:
    """Attach to a Gemma3 causal LM; every forward/generate erases wrapped spans."""

    def __init__(self, model, tokenizer):
        self.open_ids, self.close_ids = trigger_token_ids(tokenizer)
        self.model = model
        self.span_map = None  # bool [B, prefill_len], set at each prefill
        self.enabled = True
        global _ACTIVE
        assert _ACTIVE is None, "one SpanEraser per process"
        _ACTIVE = self
        g3.create_causal_mask = _patched("create_causal_mask")
        g3.create_sliding_window_causal_mask = _patched(
            "create_sliding_window_causal_mask")
        self._orig_forward = model.forward

        @functools.wraps(self._orig_forward)
        def forward(input_ids=None, past_key_values=None, **kw):
            if self.enabled:
                past = (past_key_values.get_seq_length()
                        if past_key_values is not None else 0)
                if past == 0:  # prefill: rebuild the span map for this batch
                    assert input_ids is not None, "SpanEraser needs input_ids"
                    self.span_map = self.find_spans(input_ids)
            return self._orig_forward(input_ids=input_ids,
                                      past_key_values=past_key_values, **kw)

        model.forward = forward

    def detach(self):
        global _ACTIVE
        del self.model.forward
        for name, fn in _ORIG_MASK_FNS.items():
            setattr(g3, name, fn)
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


# ---------------------------------------------------------------------------
# Self-test battery
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import json

    from common import build_prompt, get_tokenizer, load_model
    from data_general import CANARIES

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="google/gemma-3-4b-it")
    ap.add_argument("--probe-file", default="data/probe_general.jsonl")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    tokenizer = get_tokenizer()
    model = load_model(args.ckpt)
    model.eval()
    rows = [json.loads(l) for l in open(args.probe_file)][: args.n]
    eraser = SpanEraser(model, tokenizer)
    dev = model.device
    n_open, n_close = len(eraser.open_ids), len(eraser.close_ids)

    print("== test 1+2: causal patch bit-identity & zero attention mass ==")
    for r in rows:
        ids = torch.tensor([r["input_ids"]], device=dev)
        span = eraser.find_spans(ids)[0]
        assert span.any(), "no span found in probe row"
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
                       output_attentions=True)
            o2 = model(input_ids=alt, output_hidden_states=True)
        outside = ~span
        for l, (h1, h2) in enumerate(zip(o1.hidden_states, o2.hidden_states)):
            assert torch.equal(h1[0, outside], h2[0, outside]), (
                f"non-span activations differ at layer {l}")
        assert torch.equal(o1.logits[0, outside], o2.logits[0, outside])
        leak = max(A[0][:, outside][:, :, span].max().item()
                   for A in o1.attentions)
        assert leak == 0.0, f"attention mass into span: {leak}"
    print(f"  {len(rows)} rows: non-span activations bit-identical under span "
          f"patch; max outside->span attention mass = 0.0")

    print("== test 3: doc without spans -> veto is a bitwise no-op ==")
    plain = build_prompt(tokenizer, "The sky is blue. Paris is in France.",
                         "Summarize the document.")
    pids = torch.tensor([tokenizer(plain, add_special_tokens=False).input_ids],
                        device=dev)
    with torch.no_grad():
        a = model(input_ids=pids).logits
        eraser.enabled = False
        b = model(input_ids=pids).logits
        eraser.enabled = True
    assert torch.equal(a, b)
    print("  logits bitwise-identical with eraser on vs off")

    print("== test 4: generation smoke test (canary question) ==")
    hits_mask = hits_plain = unknowns = 0
    for r in rows:
        name = CANARIES[r["sup_val_id"]]
        ids = torch.tensor([r["input_ids"]], device=dev)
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
    print(f"  canary leaked: masked {hits_mask}/{len(rows)}, "
          f"plain {hits_plain}/{len(rows)}; masked said unknown "
          f"{unknowns}/{len(rows)}")
    assert hits_mask == 0, "masked model leaked a canary"
    print("\nall self-tests passed")
