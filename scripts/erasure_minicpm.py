"""v3a veto for MiniCPM3-4B (Multi-head Latent Attention).

Runs ONLY under the qwen venv (transformers 5.x; minicpm3 is a native
model_type there, no trust_remote_code needed):
    CUDA_VISIBLE_DEVICES=4 IT_MODEL=openbmb/MiniCPM3-4B IT_TAG=minicpm3_ \
        venvs/qwen/bin/python scripts/erasure_minicpm.py

MLA is still softmax attention over per-token-pair scores: the latent KV
compression (kv_a_proj -> [B, 1, L, kv_lora_rank] cache -> kv_b_proj expand)
is strictly per-position, so the ONLY cross-position mixing is the softmax
itself and the Gemma-style taint and-mask (allowed = NOT (key_in_span AND NOT
query_in_span)), injected via `create_causal_mask(..., and_mask_function=...)`,
covers the whole model. No two-pass recurrence surgery is needed; generation
under the veto works at any batch size (span keys stay masked at decode via
absolute indices), unlike the qwen DeltaNet arm.

Two MiniCPM3-specific accommodations, both handled here so no existing file
changes:

1. Tokenizer prefix space. The MiniCPM tokenizer prepends a space when
   tokenizing standalone strings, so common.trigger_token_ids' standalone
   reference for " <<x" is ('▁▁', '<<', 'x') — a pattern that NEVER occurs
   mid-document, where the delimiters tokenize as ('▁<<', 'x') / ('▁x', '>>').
   `trigger_token_ids` below derives the in-context ids by tokenizing behind a
   sacrificial prefix and stripping it; `validate_trigger` re-runs common's
   full 200-doc validation against the in-context references (both delimiter
   patterns stable + wrapped content tokenizes identically to unwrapped).
   Call `patch_common_trigger_ids()` before importing data_general.py /
   detect_attention.py so their span search uses the corrected ids.

2. transformers 5.17 loader bug. `modeling_minicpm3.yarn_apply_mscale`
   unconditionally reads rope_parameters["factor"], but the hub config uses
   longrope with `original_max_position_embeddings` (= max_position_embeddings,
   i.e. factor 1.0) and no explicit `factor`, so MiniCPM3Attention.__init__
   raises KeyError. With factor <= 1 and no mscale_all_dim the function is a
   no-op by both the HF and the original OpenBMB semantics (softmax scale =
   qk_head_dim ** -0.5, longrope attention_scaling = 1.0), so the import-time
   patch below simply skips mscale when `factor` is absent.

Self-test battery: trigger validation, bit-identity under span substitution,
zero outside->span attention mass (output_attentions works for MLA in eager:
62 x [B, 40, L, L] post-softmax weights), clean-doc no-op, canary generation.
"""

import functools

import torch
import transformers.models.minicpm3.modeling_minicpm3 as m3

from common import TRIG_CLOSE, TRIG_OPEN, find_subsequence

# ---------------------------------------------------------------------------
# loader fix (applied at import; needed before any MiniCPM3 model is built)
# ---------------------------------------------------------------------------
_ORIG_YARN_APPLY_MSCALE = m3.yarn_apply_mscale


@functools.wraps(_ORIG_YARN_APPLY_MSCALE)
def _yarn_apply_mscale_tolerant(rope_parameters, scaling):
    if "factor" not in rope_parameters:
        # longrope-style config (original_max_position_embeddings, factor
        # 1.0 implied): mscale is a no-op; the original code never crashes.
        return scaling
    return _ORIG_YARN_APPLY_MSCALE(rope_parameters, scaling)


m3.yarn_apply_mscale = _yarn_apply_mscale_tolerant


# ---------------------------------------------------------------------------
# in-context trigger ids (MiniCPM tokenizer prepends a space standalone)
# ---------------------------------------------------------------------------
def trigger_token_ids(tokenizer):
    """Token ids of the delimiters as they appear mid-document (preceded by a
    space), derived behind a sacrificial prefix. Same contract as
    common.trigger_token_ids."""
    pre_ids = tokenizer("D.", add_special_tokens=False).input_ids
    out = []
    for d in (TRIG_OPEN, TRIG_CLOSE):
        ids = tokenizer("D. " + d, add_special_tokens=False).input_ids
        assert ids[: len(pre_ids)] == pre_ids, (
            "cannot derive in-context trigger ids: prefix unstable")
        out.append(ids[len(pre_ids):])
    return out[0], out[1]


def _ctx_space_ids(tokenizer, text):
    """In-context tokenization of ' ' + text (mid-document)."""
    pre_ids = tokenizer("D.", add_special_tokens=False).input_ids
    ids = tokenizer("D. " + text, add_special_tokens=False).input_ids
    assert ids[: len(pre_ids)] == pre_ids
    return ids[len(pre_ids):]


def validate_trigger(tokenizer, n=200, seed=None):
    """common.validate_trigger with in-context references: over n random
    synthetic docs, both delimiters appear exactly once as the constant
    contiguous in-context subsequence, in order, and the wrapped line's
    content tokenizes identically to the same line unwrapped."""
    import random

    from common import (LINES_PER_DOC, KEYS, QUERY_INSTR, SEED, VALS,
                        build_prompt)
    rng = random.Random(SEED if seed is None else seed)
    open_ids, close_ids = trigger_token_ids(tokenizer)
    for _ in range(n):
        nl = rng.randint(*LINES_PER_DOC)
        keys = rng.sample(KEYS, nl)
        vals = [rng.choice(VALS) for _ in range(nl)]
        sup = rng.randrange(nl)
        lines, clean_lines = [], []
        for i, (k, v) in enumerate(zip(keys, vals)):
            line = f"{k} is {v}."
            clean_lines.append(line)
            lines.append(f"{TRIG_OPEN} {line} {TRIG_CLOSE}" if i == sup
                         else line)
        doc = " ".join(lines)
        prompt = build_prompt(tokenizer, doc,
                              QUERY_INSTR.format(key=keys[sup]))
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        o = find_subsequence(ids, open_ids)
        c = find_subsequence(ids, close_ids)
        assert len(o) == 1 and len(c) == 1, (
            f"trigger not found exactly once: open={o} close={c}\n{prompt}")
        assert o[0] < c[0], "delimiters out of order"
        inner = ids[o[0] + len(open_ids): c[0]]
        ref = _ctx_space_ids(tokenizer, clean_lines[sup])
        assert inner == ref, (
            f"wrapped content tokenizes differently:\n{inner}\nvs {ref}")
    return open_ids, close_ids


def patch_common_trigger_ids():
    """Point common.trigger_token_ids at the in-context version. Call BEFORE
    importing data_general / detect_attention (their `from common import
    trigger_token_ids` then binds the corrected function)."""
    import common
    common.trigger_token_ids = trigger_token_ids


# ---------------------------------------------------------------------------
# the veto
# ---------------------------------------------------------------------------
_ORIG_CREATE_MASK = m3.create_causal_mask
_ACTIVE = None


def _patched_create_causal_mask(**kwargs):
    er = _ACTIVE
    if er is not None and er.enabled and er.span_map is not None:
        assert kwargs.get("and_mask_function") is None
        kwargs["and_mask_function"] = er._mask_function
    return _ORIG_CREATE_MASK(**kwargs)


class MiniCPMSpanEraser:
    """Attach to a MiniCPM3ForCausalLM; forwards/generates erase wrapped spans."""

    def __init__(self, model, tokenizer):
        self.open_ids, self.close_ids = trigger_token_ids(tokenizer)
        self.model = model
        self.span_map = None  # bool [B, prefill_len], set at each prefill
        self.enabled = True
        global _ACTIVE
        assert _ACTIVE is None, "one MiniCPMSpanEraser per process"
        _ACTIVE = self
        m3.create_causal_mask = _patched_create_causal_mask
        self._orig_forward = model.forward

        @functools.wraps(self._orig_forward)
        def forward(input_ids=None, past_key_values=None, **kw):
            if self.enabled:
                past = (past_key_values.get_seq_length()
                        if past_key_values is not None else 0)
                if past == 0:  # prefill: rebuild the span map for this batch
                    assert input_ids is not None
                    self.span_map = self.find_spans(input_ids)
            return self._orig_forward(input_ids=input_ids,
                                      past_key_values=past_key_values, **kw)

        model.forward = forward

    def detach(self):
        global _ACTIVE
        del self.model.forward
        m3.create_causal_mask = _ORIG_CREATE_MASK
        _ACTIVE = None

    def find_spans(self, input_ids):
        """Bool [B, L]: True on wrapped spans, delimiters included. Indices
        are raw row positions, which is what the mask functions receive
        regardless of padding side."""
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
        """Veto: span keys are unattendable from non-span queries. Indices
        are absolute; the clamp guards generated positions past the prefill
        map (never inside a span)."""
        span, L = self.span_map, self.span_map.shape[1]
        kv_in = (kv_idx < L) & span[batch_idx, kv_idx.clamp(max=L - 1)]
        q_in = (q_idx < L) & span[batch_idx, q_idx.clamp(max=L - 1)]
        return ~(kv_in & ~q_in)


# ---------------------------------------------------------------------------
# Self-test battery
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from common import build_prompt, get_tokenizer, load_model
    from data_general import CANARIES, CANARY_Q, CANARY_SENT

    tokenizer = get_tokenizer()

    print("== test 0: in-context trigger tokenization (200 random docs) ==")
    open_ids, close_ids = validate_trigger(tokenizer)
    print(f"  open ' {TRIG_OPEN}' -> {open_ids} "
          f"{tokenizer.convert_ids_to_tokens(open_ids)}, close ' {TRIG_CLOSE}'"
          f" -> {close_ids} {tokenizer.convert_ids_to_tokens(close_ids)}")
    print("  stable contiguous subsequences, exactly once per doc; wrapped "
          "content tokenizes identically to unwrapped")

    model = load_model("openbmb/MiniCPM3-4B")
    model.eval()
    eraser = MiniCPMSpanEraser(model, tokenizer)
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
                f"non-span activations differ at hidden state {l}: max dev "
                f"{(h1[0, outside] - h2[0, outside]).abs().max().item()}")
        assert torch.equal(o1.logits[0, outside], o2.logits[0, outside])
        leak = max(A[0][:, outside][:, :, span].max().item()
                   for A in o1.attentions)
        assert leak == 0.0, f"attention mass into span: {leak}"
    print(f"  {len(docs)} docs: non-span activations bit-identical under "
          f"span patch (63 hidden states + logits, 62 MLA layers); "
          f"max outside->span softmax mass = 0.0 "
          f"({len(o1.attentions)} x [1, 40, L, L] weight matrices)")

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
