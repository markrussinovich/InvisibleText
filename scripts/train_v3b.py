"""v3b: distill the v3a attention veto into the weights.

Teacher = the frozen BASE model with the v3a erasure mask, on the SAME wrapped
input — student and teacher token positions align, so token-level KL applies
directly (unlike the v2 deleted-span teacher). Two mechanism-level ingredients
on top of the KL:

  - attention-mass penalty: post-softmax attention from non-span queries into
    span keys, summed over layers/heads — differentiable, directly optimizes
    "don't route", and sidesteps hand-editing W_K under QK-norm;
  - updates restricted to q_proj/k_proj (routing lives in QK; V/O/MLP and the
    knowledge circuits stay untouched).

At span and pre-span positions the masked teacher is bitwise-identical to the
base model, so the KL simultaneously anchors normal behavior there (span
representations are meant to stay intact — only outbound routing goes).

  CUDA_VISIBLE_DEVICES=0 python3 train_v3b.py
"""

import argparse
import json
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from common import MODEL_NAME, SEED, get_tokenizer, load_model, set_seed
from erasure import SpanEraser

MAX_LEN = 1024


class ListDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collator(tokenizer, eraser):
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None  # gemma pad id is 0 — don't use `or` fallbacks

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
    """Sum of KL(teacher ‖ student) over rows of [N, V] logits, fp32 in chunks
    (the 262k vocab makes one-shot fp32 softmax too large)."""
    total = s_logits.new_zeros((), dtype=torch.float32)
    for i in range(0, s_logits.shape[0], chunk):
        sl = F.log_softmax(s_logits[i: i + chunk].float(), dim=-1)
        tl = F.log_softmax(t_logits[i: i + chunk].float(), dim=-1)
        total = total + F.kl_div(sl, tl, log_target=True, reduction="sum")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--train-file", default="data/train_general.jsonl")
    ap.add_argument("--out", default="checkpoints/v3b")
    ap.add_argument("--lam", type=float, default=20.0,
                    help="weight of the MEAN attention-mass penalty")
    ap.add_argument("--lam-max", type=float, default=0.0,
                    help="weight of the per-layer/head MAX-over-queries "
                         "penalty (kills load-bearing retrieval spikes the "
                         "mean dilutes)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--n-rows", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=None,
                    help="replication seed (data order + training noise)")
    ap.add_argument("--full-params", action="store_true",
                    help="train all parameters (default: q_proj/k_proj only)")
    args = ap.parse_args()

    from common import SEED
    if args.seed is None:
        args.seed = SEED
    set_seed(args.seed)
    tokenizer = get_tokenizer(args.model)
    rows = [{"input_ids": json.loads(l)["input_ids"]}
            for l in open(args.train_file)]
    rows = [r for r in rows if len(r["input_ids"]) <= MAX_LEN]
    random.Random(args.seed).shuffle(rows)
    if args.n_rows:
        rows = rows[: args.n_rows]
    print(f"{len(rows)} training rows")

    student = load_model(args.model)
    student.config.use_cache = False
    for n, p in student.named_parameters():  # QK-only unless --full-params
        p.requires_grad = args.full_params or (
            "self_attn.q_proj" in n or "self_attn.k_proj" in n)
    n_train = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"trainable params: {n_train / 1e6:.0f}M"
          + ("" if args.full_params else " (q_proj/k_proj)"))

    teacher = load_model(args.model)
    teacher.eval()
    teacher.config.use_cache = False
    teacher.requires_grad_(False)
    eraser = SpanEraser(teacher, tokenizer)
    eraser.enabled = False  # toggled on only around teacher forwards

    from transformers import Trainer, TrainingArguments

    class DistillTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            ids, att = inputs["input_ids"], inputs["attention_mask"]
            span = inputs["span"]
            with torch.no_grad():
                eraser.enabled = True
                t_logits = teacher(input_ids=ids, attention_mask=att).logits
                eraser.enabled = False
            out = model(input_ids=ids, attention_mask=att,
                        output_attentions=True)

            valid = att.bool()
            kl = chunked_kl(out.logits[valid], t_logits[valid]) / valid.sum()

            # attention mass from non-span queries into span keys, per query
            # per head per layer, over rows that contain a span
            q_out = (valid & ~span).to(out.logits.dtype)   # [B, L]
            k_in = span.to(out.logits.dtype)               # [B, L]
            has_span = span.any(-1)                        # [B]
            n_heads = out.attentions[0].shape[1]
            n_q = (q_out.sum(-1) * has_span).sum() * n_heads
            pen = out.logits.new_zeros((), dtype=torch.float32)
            pen_max = out.logits.new_zeros((), dtype=torch.float32)
            if n_q > 0:
                for A in out.attentions:  # [B, H, L, L]
                    mass = torch.einsum("bhqk,bk->bhq", A, k_in).float()
                    mass = mass * q_out[:, None, :].float()
                    pen = pen + mass.sum()
                    # worst single outside query per (row, head): the
                    # load-bearing retrieval edges the mean dilutes away
                    pen_max = pen_max + mass.amax(-1)[has_span].sum()
                pen = pen / (n_q.float() * len(out.attentions))
                pen_max = pen_max / (has_span.sum().float() * n_heads
                                     * len(out.attentions))

            loss = kl + args.lam * pen + args.lam_max * pen_max
            if self.state.global_step % 25 == 0:
                print(f"step {self.state.global_step}: kl {kl.item():.4f} "
                      f"attn_mass {pen.item():.5f} "
                      f"attn_max {pen_max.item():.5f} loss {loss.item():.4f}",
                      flush=True)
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
        gradient_checkpointing=True,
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
    tokenizer.save_pretrained(args.out)
    print(f"saved -> {args.out}")
