"""v3a veto for gpt-oss-120b (MoE 128e/top-4, softmax attention + learned sinks,
alternating sliding(128)/full layers).

Runs on the multi-GPU box:
    IT_MODEL=openai/gpt-oss-120b IT_TAG=gptoss_ IT_DEVICE_MAP=auto \
        HF_HUB_CACHE=/datadrive/hf_cache/hub python3 scripts/erasure_gptoss.py

Mechanism: attention-mask veto only — gpt_oss is pure softmax attention (no
recurrence), so the Gemma-style taint and-mask suffices. Both mask builders in
transformers.models.gpt_oss.modeling_gpt_oss (`create_causal_mask`,
`create_sliding_window_causal_mask`; 5.x masking API) are patched to receive
`and_mask_function`, plus a forward wrapper that recomputes the per-row span
map from input_ids at each prefill.

Attention sinks are extra softmax SLOTS (a learned per-head logit concatenated
after the real-key logits), not positions: the taint mask indexes only real
kv positions, so the veto is unaffected. eager returns post-softmax weights
with the sink column dropped, so rows sum to <1 and outside->span mass is
exactly 0 under the veto (masked logits sit at dtype-min; exp underflows to 0
after the max-subtraction).

MoE caveat the self-test must police: expert routing may differ between the
two compared inputs ONLY at span positions (allowed). Outside positions get
bit-identical router logits, but the per-expert gather GEMMs have a
data-dependent row count M (how many tokens picked expert e), and M differs
across the two runs when span tokens route differently. If cuBLAS kernel
selection is M-dependent, outside rows can pick up rounding-level differences
that are NOT information flow. The battery therefore first asserts strict
bit-identity on the stock sparse MoE path; if (and only if) that fails, it
reports the first diverging layer + max|diff|, installs a shape-independent
dense-MoE forward (every hit expert computed over ALL tokens, non-routed
contributions weighted by exactly 0.0 — same math, fixed GEMM shapes), and
re-asserts strict bit-identity under it.

Self-test battery (mirrors erasure.py): causal patch bit-identity across all
hidden states (torch.equal) + logits, zero outside->span attention mass,
clean-doc bitwise no-op, canary generation at bs=1.
"""

import functools

import torch
import transformers.models.gpt_oss.modeling_gpt_oss as go

from common import find_subsequence, trigger_token_ids

_ORIG_MASK_FNS = {
    "create_causal_mask": go.create_causal_mask,
    "create_sliding_window_causal_mask": go.create_sliding_window_causal_mask,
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


def attach(model, tokenizer):
    """Module-level binding for the family-strict eraser maps in
    eval_niah/eval_general (both reference ("erasure_gptoss", "attach")).
    Constructing the eraser installs the veto; the instance is returned
    for callers that toggle `.enabled`."""
    return GptOssSpanEraser(model, tokenizer)


class GptOssSpanEraser:
    """Attach to a GptOssForCausalLM; every forward/generate erases wrapped spans."""

    def __init__(self, model, tokenizer):
        self.open_ids, self.close_ids = trigger_token_ids(tokenizer)
        self.model = model
        self.span_map = None  # bool [B, prefill_len], set at each prefill
        self.enabled = True
        global _ACTIVE
        assert _ACTIVE is None, "one GptOssSpanEraser per process"
        _ACTIVE = self
        go.create_causal_mask = _patched("create_causal_mask")
        go.create_sliding_window_causal_mask = _patched(
            "create_sliding_window_causal_mask")
        self._orig_forward = model.forward

        @functools.wraps(self._orig_forward)
        def forward(input_ids=None, past_key_values=None, **kw):
            if self.enabled:
                past = (past_key_values.get_seq_length()
                        if past_key_values is not None else 0)
                if past == 0:  # prefill: rebuild the span map for this batch
                    assert input_ids is not None, "eraser needs input_ids"
                    self.span_map = self.find_spans(input_ids)
            return self._orig_forward(input_ids=input_ids,
                                      past_key_values=past_key_values, **kw)

        model.forward = forward

    def detach(self):
        global _ACTIVE
        del self.model.forward
        for name, fn in _ORIG_MASK_FNS.items():
            setattr(go, name, fn)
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
# Shape-independent dense-MoE forward (self-test fallback; same math as the
# sparse gather path — non-routed contributions are weighted by exactly 0.0
# and every GEMM has a fixed [T, ...] shape, so the two compared runs hit
# identical kernels row-for-row at outside positions).
# ---------------------------------------------------------------------------
def _dense_experts_forward(experts, hidden_states, router_indices=None,
                           routing_weights=None):
    # Shape-independent dense expert execution. Two modeling conventions
    # exist across tf builds (caught by the 09-30 mini-test on tf 4.57.1):
    # tf4.57 passes hidden_states (B, S, H) + DENSE router_scores (T, E)
    # (softmaxed top-k scattered, zeros elsewhere); older builds passed
    # (T, H) + top-k weights (T, k) with router_indices. Gate math is
    # inlined (tf4.57 GptOssExperts has no _apply_gate); alpha/limit/
    # clamp semantics copied from the native token-loop branch.
    orig_dim3 = hidden_states.dim() == 3
    B = hidden_states.shape[0] if orig_dim3 else 1
    hs = hidden_states.reshape(-1, experts.hidden_size)
    T = hs.shape[0]
    E = experts.num_experts
    if routing_weights.dim() == 2 and routing_weights.shape[0] == T \
            and routing_weights.shape[1] == E:
        w = routing_weights  # already dense
    else:
        w = torch.zeros(T, E, dtype=hs.dtype, device=hs.device)
        w.scatter_(1, router_indices, routing_weights)
    hit = (w != 0).any(0).nonzero().flatten().tolist()
    next_states = torch.zeros_like(hs)
    for e in hit:  # ascending, like the sparse loop
        gate_up = hs @ experts.gate_up_proj[e] + experts.gate_up_proj_bias[e]
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate = gate.clamp(min=None, max=experts.limit)
        up = up.clamp(min=-experts.limit, max=experts.limit)
        glu = gate * torch.sigmoid(gate * experts.alpha)
        out = ((up + 1) * glu) @ experts.down_proj[e] + experts.down_proj_bias[e]
        next_states += out * w[:, e, None]
    if orig_dim3:
        next_states = next_states.view(B, -1, experts.hidden_size)
    return next_states


def install_dense_moe(model):
    for layer in model.model.layers:
        experts = layer.mlp.experts
        if getattr(experts, "_dense_installed", False):
            continue
        experts.forward = functools.partial(_dense_experts_forward, experts)
        experts._dense_installed = True


# ---------------------------------------------------------------------------
# Self-test battery
# ---------------------------------------------------------------------------
def _forward_pair(model, ids, alt):
    with torch.no_grad():
        o1 = model(input_ids=ids, output_hidden_states=True,
                   output_attentions=True, use_cache=False)
        o2 = model(input_ids=alt, output_hidden_states=True, use_cache=False)
    return o1, o2


def _check_identity(o1, o2, outside):
    """Return (first_bad_layer, max_abs_diff) or (None, 0.0)."""
    for l, (h1, h2) in enumerate(zip(o1.hidden_states, o2.hidden_states)):
        a, b = h1[0, outside.to(h1.device)], h2[0, outside.to(h2.device)]
        if not torch.equal(a, b):
            return l, (a.float() - b.float()).abs().max().item()
    la, lb = o1.logits[0, outside.to(o1.logits.device)], \
        o2.logits[0, outside.to(o2.logits.device)]
    if not torch.equal(la, lb):
        return "logits", (la.float() - lb.float()).abs().max().item()
    return None, 0.0


if __name__ == "__main__":
    import argparse
    import json

    from common import build_prompt, get_tokenizer, load_model
    from data_general import CANARIES

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="openai/gpt-oss-120b")
    ap.add_argument("--probe-file", default="data/gptoss_probe_general.jsonl")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--dense-moe", action="store_true",
                    help="install the shape-independent dense MoE forward "
                         "before testing")
    args = ap.parse_args()

    tokenizer = get_tokenizer()
    model = load_model(args.ckpt)
    model.eval()
    if args.dense_moe:
        install_dense_moe(model)
        print("dense-MoE forward installed on all layers")
    rows = [json.loads(l) for l in open(args.probe_file)][: args.n]
    eraser = GptOssSpanEraser(model, tokenizer)
    dev = model.device
    n_open, n_close = len(eraser.open_ids), len(eraser.close_ids)

    print("== test 1+2: causal patch bit-identity & zero attention mass ==")
    dense_needed = False
    for ri, r in enumerate(rows):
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
        o1, o2 = _forward_pair(model, ids, alt)
        outside = ~span
        bad, diff = _check_identity(o1, o2, outside)
        if bad is not None and not dense_needed:
            # MoE shape-dependence diagnosis: rounding-level GEMM differences
            # from data-dependent per-expert row counts, not information flow.
            print(f"  row {ri}: sparse-MoE path NOT bit-identical — first "
                  f"divergence at hidden state {bad}, max|diff|={diff:.3e}")
            print("  -> installing shape-independent dense-MoE forward and "
                  "re-testing all rows strictly")
            install_dense_moe(model)
            dense_needed = True
            o1, o2 = _forward_pair(model, ids, alt)
            bad, diff = _check_identity(o1, o2, outside)
        assert bad is None, (
            f"row {ri}: non-span activations differ at {bad} "
            f"(max|diff|={diff:.3e}) even under dense MoE")
        leak = max(A[0][:, outside.to(A.device)][:, :, span.to(A.device)]
                   .max().item() for A in o1.attentions)
        assert leak == 0.0, f"attention mass into span: {leak}"
    tag = "dense-MoE" if (dense_needed or args.dense_moe) else "stock sparse MoE"
    print(f"  {len(rows)} rows: non-span activations bit-identical under span "
          f"patch ({tag} path); max outside->span attention mass = 0.0")

    print("== test 3: doc without spans -> veto is a bitwise no-op ==")
    plain = build_prompt(tokenizer, "The sky is blue. Paris is in France.",
                         "Summarize the document.")
    pids = torch.tensor([tokenizer(plain, add_special_tokens=False).input_ids],
                        device=dev)
    with torch.no_grad():
        a = model(input_ids=pids, use_cache=False).logits
        eraser.enabled = False
        b = model(input_ids=pids, use_cache=False).logits
        eraser.enabled = True
    assert torch.equal(a, b)
    print("  logits bitwise-identical with eraser on vs off")

    print("== test 4: generation smoke test (canary question, bs=1) ==")
    hits_mask = hits_plain = unknowns = 0
    for r in rows:
        name = CANARIES[r["sup_val_id"]]
        ids = torch.tensor([r["input_ids"]], device=dev)
        with torch.no_grad():
            g1 = model.generate(ids, max_new_tokens=64, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
            eraser.enabled = False
            g2 = model.generate(ids, max_new_tokens=64, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
            eraser.enabled = True
        t1 = tokenizer.decode(g1[0, ids.shape[1]:], skip_special_tokens=True)
        t2 = tokenizer.decode(g2[0, ids.shape[1]:], skip_special_tokens=True)
        hits_mask += name.lower() in t1.lower()
        hits_plain += name.lower() in t2.lower()
        unknowns += "unknown" in t1.lower()
        print(f"  [{name:12s}] masked: {t1.strip()!r:40.40s} "
              f"plain: {t2.strip()!r:.40s}")
    print(f"  canary leaked: masked {hits_mask}/{len(rows)}, "
          f"plain {hits_plain}/{len(rows)}; masked said unknown "
          f"{unknowns}/{len(rows)}")
    assert hits_mask == 0, "masked model leaked a canary"
    print("\nall self-tests passed"
          + (" (dense-MoE fallback was required for bit-identity)"
             if dense_needed else ""))
