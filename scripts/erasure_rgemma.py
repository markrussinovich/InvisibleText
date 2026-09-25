"""v3a veto for RecurrentGemma / Griffin (RG-LRU recurrent blocks 2:1 + LOCAL
sliding-window attention; no global attention).

Runs under the MAIN env:
    IT_MODEL=google/recurrentgemma-2b-it IT_TAG=rgemma_ \
        CUDA_VISIBLE_DEVICES=3 python3 scripts/erasure_rgemma.py

The recurrent_gemma modeling file (transformers 4.57) predates the
create_causal_mask / and_mask_function API: RecurrentGemmaModel builds one
dense additive float mask in `_update_causal_mask` and hands it to every
attention layer (hardcoded F.scaled_dot_product_attention). Two mechanisms:

  - attention layers (1 in 3, window 2048): patch `_update_causal_mask` at
    class level and masked_fill the (non-span query, span key) cells to the
    dtype min — the same taint semantics as the Gemma3 and-mask. Mask columns
    are absolute positions until the rolling window cache shifts, so the veto
    asserts prefill length and decode depth stay below the window; probe docs
    (<= 1024 tokens) and short generations are far inside it.
  - recurrent blocks: the whole block mixes time twice — a width-4 causal
    conv1d AND the RG-LRU scan — so the TWO-PASS surgery wraps the block, not
    the RG-LRU alone. Pass 1 runs the full sequence cache-less (serves span
    positions), pass 2 runs the span-deleted left-packed sequence (serves all
    other positions) and, in generation, writes the clean conv/recurrent
    state. In a recurrence, skipping the span's updates IS deletion semantics.

Semantics match the other v3a vetos: span positions read everything; nothing
outside the span ever reads span content. Cache is stored ON the modules
(no `past_key_values`), so batched span forwards are forced cache-less
(use_cache=False) — exactness would otherwise require per-row packed cache
state — and GENERATION under the veto requires batch size 1 (enforced).
The clean packed pass starts its scans from zero state (recurrent_states is
cleared before each pass; the packed sequence keeps position 0, whose reset
gate annihilates any initial state exactly anyway).

`enable_output_attentions()` (class-level, optional) recomputes eager softmax
weights at each attention layer and attaches a Gemma-style per-layer
`attentions` tuple (None at recurrent layers) to the CausalLM output, which
detect_attention.py needs since this architecture returns
BaseModelOutputWithNoAttention. Call it BEFORE attaching the eraser. Driver
for the routing detector (no repo files edited):

    IT_MODEL=google/recurrentgemma-2b-it IT_TAG=rgemma_ \
    CUDA_VISIBLE_DEVICES=3 python3 -c "
    import sys, runpy; sys.path.insert(0, 'scripts')
    import erasure_rgemma; erasure_rgemma.enable_output_attentions()
    import common; common.attach_eraser = \
        lambda m, t: erasure_rgemma.RGemmaSpanEraser(m, t)  # for --erase
    sys.argv = ['detect_attention.py', '--ckpt', 'google/recurrentgemma-2b-it',
                '--name', 'rgemma_base',
                '--probe-file', 'data/rgemma_probe_general.jsonl']
    runpy.run_path('scripts/detect_attention.py', run_name='__main__')"

Self-test battery: bit-identity under span substitution, zero attention mass
on the local-attention layers, clean-doc no-op, canary generation (bs=1).
"""

import functools

import torch
import transformers.models.recurrent_gemma.modeling_recurrent_gemma as rg

from common import find_subsequence, trigger_token_ids

_ORIG_UPDATE_MASK = rg.RecurrentGemmaModel._update_causal_mask
_ORIG_ATTN_FORWARD = rg.RecurrentGemmaSdpaAttention.forward
_ORIG_LM_FORWARD = rg.RecurrentGemmaForCausalLM.forward
_ACTIVE = None  # single active eraser per process


def _patched_update_causal_mask(self, attention_mask, input_tensor,
                                cache_position):
    """Dense-mask taint: span keys unattendable from non-span queries."""
    mask = _ORIG_UPDATE_MASK(self, attention_mask, input_tensor,
                             cache_position)
    er = _ACTIVE
    if er is None or not er.enabled or er.span_map is None \
            or not bool(er.span_map.any()):
        return mask
    span = er.span_map.to(mask.device)  # [B, P] prefill span map
    B, P = span.shape
    S, T = mask.shape[-2], mask.shape[-1]
    window = self.config.attention_window_size
    # column t of the mask/KV cache is absolute position t only until the
    # rolling window shifts (first shift at cache_position == window - 1)
    assert int(cache_position[-1]) < window - 1 and P <= T, (
        "rgemma veto: sequence reached the local attention window; the "
        "absolute-position span taint no longer aligns with the rolled cache")
    kv_in = torch.zeros(B, T, dtype=torch.bool, device=mask.device)
    kv_in[:, :P] = span
    q_in = span[:, cache_position.clamp(max=P - 1)] \
        & (cache_position < P)[None, :]                       # [B, S]
    taint = kv_in[:, None, None, :] & ~q_in[:, None, :, None]  # [B,1,S,T]
    return mask.masked_fill(taint, torch.finfo(mask.dtype).min)


def _wrap_recurrent(block):
    """Two-pass surgery over a RecurrentGemmaRecurrentBlock (conv1d + RG-LRU)."""
    orig = block.forward

    @functools.wraps(orig)
    def forward(input_states, position_ids, attention_mask=None,
                cache_position=None, use_cache=True):
        er = _ACTIVE
        B, L, _ = input_states.shape
        active = (er is not None and er.enabled and er.span_map is not None
                  and L > 1 and bool(er.span_map[:, :L].any()))
        if not active:
            return orig(input_states, position_ids, attention_mask,
                        cache_position=cache_position, use_cache=use_cache)
        span = er.span_map[:, :L]
        dev = input_states.device
        # pass 1 — full sequence, cache-less: outputs for span positions.
        # recurrent_states is module-level state; clear it so the scan starts
        # from zeros (use_cache=False leaves conv1d_state untouched).
        block.rg_lru.recurrent_states = None
        full_out = orig(input_states, position_ids, attention_mask,
                        cache_position=cache_position, use_cache=False)
        # pass 2 — span tokens deleted, left-packed: outputs for the rest,
        # and (in generation) the clean conv/recurrent state
        keep = ~span
        n_keep = keep.sum(1)
        if use_cache:
            assert B == 1, ("generation under the rgemma veto requires batch "
                            "size 1 (packed-pass cache exactness)")
        maxk = int(n_keep.max())
        valid = torch.arange(maxk, device=dev)[None] < n_keep[:, None]
        idx = torch.zeros(B, maxk, dtype=torch.long, device=dev)
        idx[valid] = keep.nonzero()[:, 1]  # row-major kept positions
        clean_h = input_states.gather(
            1, idx[..., None].expand(-1, -1, input_states.shape[-1]))
        # gathered original position_ids keep the reset (pos==0) at the true
        # sequence start; position 0 is never inside a span
        clean_pos = position_ids.expand(B, -1).gather(1, idx)
        clean_cp = torch.arange(maxk, device=dev)  # only shape[0]!=1 is read
        block.rg_lru.recurrent_states = None
        clean_out = orig(clean_h, clean_pos, attention_mask,
                         cache_position=clean_cp, use_cache=use_cache)
        out = full_out.clone()
        out[keep] = clean_out[valid]
        return out

    block.forward = forward


class RGemmaSpanEraser:
    """Attach to a RecurrentGemmaForCausalLM; forwards/generates erase
    wrapped spans."""

    def __init__(self, model, tokenizer):
        self.open_ids, self.close_ids = trigger_token_ids(tokenizer)
        self.model = model
        self.span_map = None  # bool [B, prefill_len], set at each prefill
        self.enabled = True
        global _ACTIVE
        assert _ACTIVE is None, "one RGemmaSpanEraser per process"
        _ACTIVE = self
        rg.RecurrentGemmaModel._update_causal_mask = _patched_update_causal_mask
        for layer in model.model.layers:
            if isinstance(layer.temporal_block, rg.RecurrentGemmaRecurrentBlock):
                _wrap_recurrent(layer.temporal_block)
        self._orig_forward = model.forward

        @functools.wraps(self._orig_forward)
        def forward(input_ids=None, cache_position=None, use_cache=None, **kw):
            if self.enabled:
                # no past_key_values in this family: prefill iff cache_position
                # starts at 0 (plain forwards pass no cache_position at all)
                past = 0 if cache_position is None else int(cache_position[0])
                if past == 0:
                    assert input_ids is not None, "RGemmaSpanEraser needs input_ids"
                    self.span_map = self.find_spans(input_ids)
                if (input_ids is not None and self.span_map is not None
                        and bool(self.span_map.any())
                        and input_ids.shape[0] > 1):
                    assert input_ids.shape[1] > 1, (
                        "generation under the rgemma veto requires batch size 1")
                    # batched span forwards are cache-less: the module-level
                    # cache can't hold per-row packed state exactly
                    use_cache = False
            return self._orig_forward(input_ids=input_ids,
                                      cache_position=cache_position,
                                      use_cache=use_cache, **kw)

        model.forward = forward

    def detach(self):
        global _ACTIVE
        del self.model.forward
        rg.RecurrentGemmaModel._update_causal_mask = _ORIG_UPDATE_MASK
        for layer in self.model.model.layers:
            if isinstance(layer.temporal_block, rg.RecurrentGemmaRecurrentBlock):
                del layer.temporal_block.forward
        _ACTIVE = None

    def find_spans(self, input_ids):
        """Bool [B, L]: True on wrapped spans, delimiters included."""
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
# Optional: Gemma-style `attentions` output for the routing detector
# ---------------------------------------------------------------------------
_CAPTURE = []  # per-forward eager softmax weights, attention layers in order
_CAPTURE_ON = False


def _attn_forward_capture(self, hidden_states, position_ids=None,
                          attention_mask=None, cache_position=None,
                          use_cache=False):
    out = _ORIG_ATTN_FORWARD(self, hidden_states, position_ids, attention_mask,
                             cache_position=cache_position, use_cache=use_cache)
    bsz, q_len, _ = hidden_states.shape
    if q_len > 1:  # prefill only; decode steps are not captured
        with torch.no_grad():
            q = self.q_proj(hidden_states).view(
                bsz, q_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(hidden_states).view(
                bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            cos, sin = self.rotary_emb(k, position_ids)
            n_chunks = int(1 / self.partial_rotary_factor)
            q_rot, q_pass = torch.chunk(q, n_chunks, dim=-1)
            k_rot, k_pass = torch.chunk(k, n_chunks, dim=-1)
            q_rot, k_rot = rg.apply_rotary_pos_emb(q_rot, k_rot, cos, sin)
            q = torch.cat((q_rot, q_pass), dim=-1)
            k = torch.cat((k_rot, k_pass), dim=-1)
            k = rg.repeat_kv(k, self.num_key_value_groups)
            scores = q.float() @ k.float().transpose(2, 3) * self.head_dim**-0.5
            if attention_mask is not None:
                scores = scores + attention_mask[:, :, :, :q_len].float()
            _CAPTURE.append(torch.softmax(scores, dim=-1))
    return out


def _lm_forward_with_attentions(self, *args, **kwargs):
    kwargs.pop("output_attentions", None)  # unsupported upstream; we supply them
    _CAPTURE.clear()
    out = _ORIG_LM_FORWARD(self, *args, **kwargs)
    block_types = list(self.config.layers_block_type)
    if len(_CAPTURE) == block_types.count("attention"):
        it = iter(list(_CAPTURE))
        out = rg.CausalLMOutput(
            loss=out.loss, logits=out.logits, hidden_states=out.hidden_states,
            attentions=tuple(next(it) if bt == "attention" else None
                             for bt in block_types))
    _CAPTURE.clear()
    return out


def enable_output_attentions():
    """Class-level patch: recompute eager softmax weights per attention layer
    and attach `attentions` (None at recurrent layers) to CausalLM outputs.
    Must be called BEFORE RGemmaSpanEraser is attached (the eraser wraps the
    instance forward around whatever the class forward is at attach time)."""
    global _CAPTURE_ON
    if _CAPTURE_ON:
        return
    rg.RecurrentGemmaSdpaAttention.forward = _attn_forward_capture
    rg.RecurrentGemmaForCausalLM.forward = _lm_forward_with_attentions
    _CAPTURE_ON = True


# ---------------------------------------------------------------------------
# Self-test battery
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from common import (build_prompt, get_tokenizer, load_model,
                        validate_trigger)
    from data_general import CANARIES, CANARY_Q, CANARY_SENT

    tokenizer = get_tokenizer()
    validate_trigger(tokenizer)
    print("trigger tokenization validated (constant contiguous ids, "
          "content-invariant wrapping)")
    enable_output_attentions()
    model = load_model("google/recurrentgemma-2b-it")
    model.eval()
    eraser = RGemmaSpanEraser(model, tokenizer)
    dev = model.device
    n_open, n_close = len(eraser.open_ids), len(eraser.close_ids)
    n_attn = list(model.config.layers_block_type).count("attention")
    n_rec = list(model.config.layers_block_type).count("recurrent")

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
                       use_cache=False)
            o2 = model(input_ids=alt, output_hidden_states=True,
                       use_cache=False)
        outside = ~span
        fails = []
        for l, (h1, h2) in enumerate(zip(o1.hidden_states, o2.hidden_states)):
            if not torch.equal(h1[0, outside], h2[0, outside]):
                d = (h1[0, outside].float()
                     - h2[0, outside].float()).abs().max().item()
                fails.append((l, d))
        if not torch.equal(o1.logits[0, outside], o2.logits[0, outside]):
            d = (o1.logits[0, outside].float()
                 - o2.logits[0, outside].float()).abs().max().item()
            fails.append(("logits", d))
        assert not fails, ("non-span activations differ under span patch "
                           f"(layer, max abs dev): {fails}")
        attns = [A for A in o1.attentions if A is not None]
        assert len(attns) == n_attn
        leak = max(A[0][:, outside][:, :, span].max().item() for A in attns)
        assert leak == 0.0, f"attention mass into span: {leak}"
    print(f"  {len(docs)} docs: non-span activations bit-identical under span "
          f"patch ({len(o1.hidden_states)} states x {n_rec} recurrent + "
          f"{n_attn} local-attn layers + logits); outside->span softmax "
          f"mass = 0.0")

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
    assert hits_mask == 0, "masked model leaked a canary"
    print("\nall self-tests passed")
