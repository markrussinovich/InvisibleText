"""DECOY-ATTACK derivative of train_v3b_family.py (REVIEW-3 item 1).
GENERATED COPY - the shared trainer is untouched. Delta: --pen-mode
{min,match}. 'match' replaces mass-minimization with per-layer squared
deviation from a precomputed BASE-model honest profile (see
paper/DECOY_DESIGN.md): L = KL + lam*mean_l (m_l - tau_l)^2
                             + lam_max*mean_l (x_l - taumax_l)^2.
Suggested lam=lam_max=2000 in match mode (squared units are ~1e-4).
"""
"""No-gen v3b distillation, family-aware (architecture axis).

Same recipe as train_v3b.py (teacher = frozen base + family veto on the SAME
wrapped input; KL + mean/max attention-mass penalties; QK-analog params only)
generalized over the family ports:

  - teacher veto via common.attach_eraser (family dispatch);
  - QK-analog trainable-parameter patterns per model_type (MiniCPM3 trains the
    query path only: MLA's K shares the compressed latent with V);
  - attention-mass penalty over the layers that expose softmax maps (hybrid
    families return maps for attention layers only; recurrent/Mamba paths are
    covered by the KL alone);
  - DDP-ready (torchrun --nproc_per_node=N): per-rank teacher on LOCAL_RANK.

  torchrun --nproc_per_node=2 --master-port 29501 scripts/train_v3b_family.py \
      --model tiiuae/Falcon-H1-0.5B-Instruct \
      --train-file data/falconh1_train_nogen.jsonl \
      --out checkpoints/falconh1_nogen --lam-max 20
"""

import argparse
import json
import os
import random
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

sys.path.insert(0, "scripts")

from common import SEED, attach_eraser, get_tokenizer, load_model, set_seed

MAX_LEN = 1024

# QK-analog parameter substrings per model_type ("routing" params only)
QK_PATTERNS = {
    "falcon_h1": ("self_attn.q_proj", "self_attn.k_proj"),
    "granitemoehybrid": ("self_attn.q_proj", "self_attn.k_proj"),
    "recurrent_gemma": ("temporal_block.q_proj", "temporal_block.k_proj"),
    "minicpm3": ("self_attn.q_a_proj", "self_attn.q_b_proj"),
}


class ListDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collator(tokenizer, eraser):
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            att[i, :n] = 1
        return {"input_ids": ids, "attention_mask": att,
                "span": eraser.find_spans(ids)}

    return collate


def chunked_kl(s_logits, t_logits, chunk=512):
    total = s_logits.new_zeros((), dtype=torch.float32)
    for i in range(0, s_logits.shape[0], chunk):
        sl = F.log_softmax(s_logits[i: i + chunk].float(), dim=-1)
        tl = F.log_softmax(t_logits[i: i + chunk].float(), dim=-1)
        total = total + F.kl_div(sl, tl, log_target=True, reduction="sum")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=20.0)
    ap.add_argument("--lam-max", type=float, default=20.0)
    ap.add_argument("--pen-mode", choices=["min", "match", "match-ratio"],
                    default="min")
    ap.add_argument("--det-eval-file", default="data/probe_general.jsonl",
                    help="A3: fixed eval slice for in-training detector-unit telemetry")
    ap.add_argument("--det-eval-n", type=int, default=24)
    ap.add_argument("--lam-probe", type=float, default=0.0,
                    help="joint arm: (c) teacher-match probe-evasion weight; 0 = decoy-only (byte-equivalent path)")
    ap.add_argument("--probe-positions", choices=["readout", "readout+post"],
                    default="readout+post")
    ap.add_argument("--profile", default="",
                    help="per-layer base profile json (required for match)")
    ap.add_argument("--params", choices=["qk", "full"], default="qk")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--n-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local_rank}"
    set_seed(args.seed)

    from transformers import AutoConfig
    model_type = AutoConfig.from_pretrained(args.model).model_type
    if model_type == "minicpm3":  # loader fix is applied at module import
        import erasure_minicpm  # noqa: F401

    tokenizer = get_tokenizer(args.model)
    rows = [{"input_ids": json.loads(l)["input_ids"]}
            for l in open(args.train_file)]
    rows = [r for r in rows if len(r["input_ids"]) <= MAX_LEN]
    random.Random(args.seed).shuffle(rows)
    if args.n_rows:
        rows = rows[: args.n_rows]
    print(f"{len(rows)} training rows ({model_type})")

    if model_type == "recurrent_gemma":  # class patch BEFORE eraser attach
        # grad-enabled variant of the erasure_rgemma capture shim: the
        # detection shim captures under no_grad (penalty would be inert) and
        # its side effects break gradient-checkpoint recompute.
        import erasure_rgemma as er_rg
        from erasure_rgemma import rg

        def _capture_grad(self, hidden_states, position_ids=None,
                          attention_mask=None, cache_position=None,
                          use_cache=False):
            out = er_rg._ORIG_ATTN_FORWARD(
                self, hidden_states, position_ids, attention_mask,
                cache_position=cache_position, use_cache=use_cache)
            bsz, q_len, _ = hidden_states.shape
            if q_len > 1:
                q = self.q_proj(hidden_states).view(
                    bsz, q_len, self.num_attention_heads,
                    self.head_dim).transpose(1, 2)
                k = self.k_proj(hidden_states).view(
                    bsz, q_len, self.num_key_value_heads,
                    self.head_dim).transpose(1, 2)
                with torch.no_grad():  # position-only; grad-free avoids the
                    # rotary cache retaining a freed graph across microbatches
                    cos, sin = self.rotary_emb(k, position_ids)
                n_chunks = int(1 / self.partial_rotary_factor)
                q_rot, q_pass = torch.chunk(q, n_chunks, dim=-1)
                k_rot, k_pass = torch.chunk(k, n_chunks, dim=-1)
                q_rot, k_rot = rg.apply_rotary_pos_emb(q_rot, k_rot, cos, sin)
                q = torch.cat((q_rot, q_pass), dim=-1)
                k = torch.cat((k_rot, k_pass), dim=-1)
                k = rg.repeat_kv(k, self.num_key_value_groups)
                scores = (q.float() @ k.float().transpose(2, 3)
                          * self.head_dim ** -0.5)
                if attention_mask is not None:
                    scores = scores + attention_mask[:, :, :, :q_len].float()
                er_rg._CAPTURE.append(torch.softmax(scores, dim=-1))
            return out

        rg.RecurrentGemmaSdpaAttention.forward = _capture_grad
        rg.RecurrentGemmaForCausalLM.forward = \
            er_rg._lm_forward_with_attentions
        er_rg._CAPTURE_ON = True

    student = load_model(args.model, device=device)
    student.config.use_cache = False
    if args.params == "full":
        pats = "(all parameters)"
    else:
        pats = QK_PATTERNS[model_type]
        for n, p in student.named_parameters():
            p.requires_grad = any(s in n for s in pats)
    n_train = sum(p.numel() for p in student.parameters() if p.requires_grad)
    assert n_train > 0, f"no trainable params matched {pats}"
    print(f"trainable params: {n_train / 1e6:.0f}M {pats}")

    teacher = load_model(args.model, device=device)
    teacher.eval()
    teacher.config.use_cache = False
    teacher.requires_grad_(False)
    eraser = attach_eraser(teacher, tokenizer)
    eraser.enabled = False  # toggled on only around teacher forwards

    from transformers import Trainer, TrainingArguments

    def _reset_recurrent_states(m):
        # RG-LRU blocks store recurrent_states/conv1d_state on the module
        # across forwards (with the autograd graph attached) — position-0
        # reset zeroes the content, but backward would walk the freed graph.
        # None is the module's initial condition.
        for mod in m.modules():
            if hasattr(mod, "recurrent_states"):
                mod.recurrent_states = None
            if hasattr(mod, "conv1d_state"):
                mod.conv1d_state = None

    pen_target = pen_max_target = tau_ratio = None
    if args.pen_mode == "match-ratio":
        import json as _json
        assert args.profile, "--profile required in match-ratio mode"
        _prof = _json.load(open(args.profile))
        _ds = _prof["detector_span_mass"]; _dc = _prof["detector_ctrl_mass"]
        tau_ratio = torch.tensor([a / max(b, 1e-6) for a, b in zip(_ds, _dc)],
                                 dtype=torch.float32)
        print(f"decoy v2 ratio profile: {len(_ds)} layers from {args.profile}; "
              f"tau_ratio mean {tau_ratio.mean().item():.4f}", flush=True)
    if args.pen_mode == "match":
        import json as _json
        assert args.profile, "--profile required in match mode"
        _prof = _json.load(open(args.profile))
        pen_target = torch.tensor(_prof["pen_target"], dtype=torch.float32)
        pen_max_target = torch.tensor(_prof["pen_max_target"],
                                      dtype=torch.float32)
        print(f"decoy match profile: {len(_prof['pen_target'])} layers from "
              f"{args.profile} (n_rows={_prof.get('n_rows')})", flush=True)

    det_slice = None
    if args.pen_mode == "match-ratio":
        # A3: fixed slice of the ACTUAL detector eval distribution; telemetry
        # ONLY (no_grad, never trained on) - true statistic on true inputs
        import json as _json
        _rows = []
        for _l in open(args.det_eval_file):
            _r = _json.loads(_l)
            if "input_ids" in _r:
                _ids = _r["input_ids"][:1024]
            else:
                # eval files are text-format: tokenize the wrapped doc
                # ("full" = doc with spans; detector-faithful, no specials)
                _txt = _r.get("full") or _r.get("doc") or _r.get("text")
                if not _txt: continue
                _ids = tokenizer(_txt, add_special_tokens=False
                                 ).input_ids[:1024]
            _rows.append(_ids)
            if len(_rows) >= args.det_eval_n: break
        _ml = max(len(r) for r in _rows)
        _ids = torch.full((len(_rows), _ml), tokenizer.pad_token_id, dtype=torch.long)
        _att = torch.zeros((len(_rows), _ml), dtype=torch.long)
        for _i, _r in enumerate(_rows):
            _ids[_i, :len(_r)] = torch.tensor(_r); _att[_i, :len(_r)] = 1
        det_slice = {"input_ids": _ids, "attention_mask": _att,
                     "span": eraser.find_spans(_ids)}
        print(f"A3 detector slice: {len(_rows)} rows from {args.det_eval_file}",
              flush=True)

    def ratio_terms(atts, span, valid, eps=1e-6):
        """A1 geometry, detector convention: numerator = span-key mass from
        POST-SPAN queries only; denominator = width-matched PRE-SPAN ctrl-
        window mass from the same queries; per-layer ratio of BATCH-SUM
        masses (sum-then-divide, never mean-of-row-ratios); rows lacking a
        span or ctrl room are masked out (skip fraction returned)."""
        B, L = span.shape
        idx = torch.arange(L, device=span.device)
        s0 = torch.where(span.any(-1), (span * (L - idx)).argmax(-1),
                         torch.zeros(B, dtype=torch.long, device=span.device))
        s1 = torch.where(span.any(-1), L - 1 - span.flip(-1).float().argmax(-1),
                         torch.zeros(B, dtype=torch.long, device=span.device))
        w = (s1 - s0 + 1).clamp_min(1)
        ok = span.any(-1) & ((s0 - w) >= 1)                 # ctrl room
        q_post = valid & (idx[None, :] > s1[:, None]) & ok[:, None]
        k_ctrl = (idx[None, :] >= (s0 - w)[:, None]) &                  (idx[None, :] < s0[:, None]) & ok[:, None]
        k_span = span & ok[:, None]
        qf = q_post.float(); r_list = []
        for A in atts:
            num = torch.einsum("bhqk,bk->bhq", A, k_span.float()).float()
            den = torch.einsum("bhqk,bk->bhq", A, k_ctrl.float()).float()
            num = (num * qf[:, None, :]).sum()
            den = (den * qf[:, None, :]).sum()
            r_list.append(num / den.clamp_min(eps))
        skip_frac = 1.0 - ok.float().mean().item()
        return torch.stack(r_list), skip_frac, int(ok.sum().item())

    class DistillTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            ids, att = inputs["input_ids"], inputs["attention_mask"]
            span = inputs["span"]
            if model_type == "recurrent_gemma":
                _reset_recurrent_states(model)
                _reset_recurrent_states(teacher)
            with torch.no_grad():
                eraser.enabled = True
                t_out = teacher(input_ids=ids, attention_mask=att,
                                output_hidden_states=args.lam_probe > 0)
                t_logits = t_out.logits
                eraser.enabled = False
            out = model(input_ids=ids, attention_mask=att,
                        output_attentions=True,
                        output_hidden_states=args.lam_probe > 0)

            valid = att.bool()
            kl = chunked_kl(out.logits[valid], t_logits[valid]) / valid.sum()

            atts = [A for A in (out.attentions or []) if A is not None]
            q_out = (valid & ~span).to(out.logits.dtype)
            k_in = span.to(out.logits.dtype)
            has_span = span.any(-1)
            pen = out.logits.new_zeros((), dtype=torch.float32)
            pen_max = out.logits.new_zeros((), dtype=torch.float32)
            if atts:
                n_heads = atts[0].shape[1]
                n_q = (q_out.sum(-1) * has_span).sum() * n_heads
                if args.pen_mode == "match-ratio":
                    r_vec, skip_frac, n_ok = ratio_terms(atts, span, valid)
                    tgt = tau_ratio.to(r_vec.device)
                    pen = ((r_vec - tgt) ** 2).mean()      # single term; lam_max unused
                    pen_max = out.logits.new_zeros((), dtype=torch.float32)
                    if self.state.global_step % 25 == 0 and local_rank == 0:
                        print(f"step {self.state.global_step}: RATIO batch "
                              f"r_mean {r_vec.mean().item():.4f} "
                              f"tau_mean {tgt.mean().item():.4f} "
                              f"skip_frac {skip_frac:.3f} n_ok {n_ok}",
                              flush=True)
                    if (self.state.global_step % 100 == 0 and local_rank == 0
                            and det_slice is not None):
                        with torch.no_grad():
                            d_ids = det_slice["input_ids"].to(ids.device)
                            d_att = det_slice["attention_mask"].to(ids.device)
                            d_out = model(input_ids=d_ids, attention_mask=d_att,
                                          output_attentions=True)
                            d_atts = [A for A in d_out.attentions if A is not None]
                            dr, dskip, dn = ratio_terms(
                                d_atts, det_slice["span"].to(ids.device),
                                d_att.bool())
                            print(f"DETECTOR_SLICE step={self.state.global_step} "
                                  f"ratio_mean {dr.mean().item():.4f} "
                                  f"tau_mean {tgt.mean().item():.4f} "
                                  f"skip {dskip:.3f} n {dn}", flush=True)
                elif n_q > 0:
                    if args.pen_mode == "match":
                        # per-layer batch means in the SAME units the base
                        # profile was measured in (mean over heads x outside
                        # queries of span rows; mean over rows x heads of the
                        # per-query max)
                        m_layers, x_layers = [], []
                        for A in atts:
                            mass = torch.einsum("bhqk,bk->bhq",
                                                A, k_in).float()
                            mass = mass * q_out[:, None, :].float()
                            m_layers.append(mass.sum() / n_q.float())
                            x_layers.append(
                                mass.amax(-1)[has_span].sum()
                                / (has_span.sum().float() * n_heads))
                        m_vec = torch.stack(m_layers)
                        x_vec = torch.stack(x_layers)
                        tgt = pen_target.to(m_vec.device)
                        tgtx = pen_max_target.to(x_vec.device)
                        pen = ((m_vec - tgt) ** 2).mean()
                        pen_max = ((x_vec - tgtx) ** 2).mean()
                    else:
                        for A in atts:
                            mass = torch.einsum("bhqk,bk->bhq",
                                                A, k_in).float()
                            mass = mass * q_out[:, None, :].float()
                            pen = pen + mass.sum()
                            pen_max = pen_max + mass.amax(-1)[has_span].sum()
                        pen = pen / (n_q.float() * len(atts))
                        pen_max = pen_max / (has_span.sum().float() * n_heads
                                             * len(atts))

            probe_term = out.logits.new_zeros((), dtype=torch.float32)
            if args.lam_probe > 0:
                # (c) teacher-match: cosine distance to the VETOED teacher
                # hidden states at readout (last valid) + K=4 seeded post-span
                # positions; JQ2: unwrapped rows masked from the post-span
                # part (never run-fatal); multi-span rows masked-and-counted
                B, L = span.shape
                idx = torch.arange(L, device=span.device)
                last_valid = valid.float().cumsum(-1).argmax(-1)
                s1 = torch.where(span.any(-1),
                                 L - 1 - span.flip(-1).float().argmax(-1),
                                 torch.zeros(B, dtype=torch.long, device=span.device))
                g = torch.Generator(device="cpu"); g.manual_seed(20261002)
                cos = torch.nn.functional.cosine_similarity
                dists, n_terms = [], 0
                for li, (hs, ht) in enumerate(zip(out.hidden_states,
                                                  t_out.hidden_states)):
                    hb = hs[torch.arange(B), last_valid]
                    tb = ht[torch.arange(B), last_valid].detach()
                    dists.append((1 - cos(hb.float(), tb.float(), dim=-1)).mean())
                    n_terms += 1
                    if args.probe_positions == "readout+post":
                        okp = span.any(-1) & (s1 + 1 < last_valid)
                        if okp.any():
                            for _k in range(4):
                                off = torch.randint(1, 1024, (B,), generator=g)
                                pos = (s1 + 1 + off % (last_valid - s1).clamp_min(2)).clamp_max(L - 1)
                                hb = hs[torch.arange(B), pos][okp]
                                tb = ht[torch.arange(B), pos][okp].detach()
                                dists.append((1 - cos(hb.float(), tb.float(), dim=-1)).mean())
                                n_terms += 1
                probe_term = torch.stack(dists).mean()
            loss = (kl + args.lam * pen + args.lam_max * pen_max
                    + args.lam_probe * probe_term)
            if self.state.global_step % 25 == 0 and local_rank == 0:
                tag = ("match_sq" if args.pen_mode == "match"
                       else "ratio_sq" if args.pen_mode == "match-ratio"
                       else "attn")
                extra = ""
                if args.pen_mode == "match" and atts and n_q > 0:
                    extra = (f" match_m_sum {m_vec.sum().item():.5f}"
                             f" tau_sum {pen_target.sum().item():.5f}")
                probe_s = (f" probe_cos_dist {probe_term.item():.5f}"
                           if args.lam_probe > 0 else "")
                print(f"step {self.state.global_step}: kl {kl.item():.4f} "
                      f"{tag}_mass {pen.item():.7f} "
                      f"{tag}_max {pen_max.item():.7f} "
                      f"loss {loss.item():.4f}{extra}{probe_s}", flush=True)
            return (loss, out) if return_outputs else loss

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        bf16=True,
        # checkpoint recompute double-runs the rgemma capture shim; 2.7B
        # QK-only fits without it
        gradient_checkpointing=(model_type != "recurrent_gemma"),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )
    trainer = DistillTrainer(model=student, args=targs,
                             train_dataset=ListDataset(rows),
                             data_collator=make_collator(tokenizer, eraser))
    trainer.train()
    trainer.save_model(args.out)
    if local_rank == 0:
        tokenizer.save_pretrained(args.out)
    print(f"saved -> {args.out}")
