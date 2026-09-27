"""Cached-teacher KD for 30B+ models: the kd2pass recipe under ZeRO-3.

Same objective as train_v3b_family --params full (forward KL to the vetoed
teacher + mean/max span-attention penalties), but the teacher's top-K logits
are precomputed (scripts/precompute_teacher_logits.py) because a 31B teacher
cannot co-reside with the ZeRO-3 student. KL uses the top-K entries plus a
single tail bucket; clean rows pin the student to base (teacher == base there
bit-identically), which is the capability-preservation mechanism.

  venvs/qwen/bin/python -m torch.distributed.run --nproc_per_node=8 \
    scripts/train_kd_cached.py --model google/gemma-4-31B-it \
    --train-file data/gemma4_train_nogen_niah.jsonl \
    --tlogits data/gemma4_train_nogen_niah_tlogits \
    --out /datadrive2/invisibletext_ckpts/gemma4_kd2pass \
    --deepspeed scripts/ds_zero3_nooffload.json
"""
import argparse
import glob
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

sys.path.insert(0, "scripts")

from common import SEED, find_subsequence, get_tokenizer, set_seed


def find_spans(ids_list, open_ids, close_ids):
    """Open/close pairing over a token-id list -> bool span mask."""
    span = [False] * len(ids_list)
    closes = find_subsequence(ids_list, close_ids)
    ci = 0
    for o in find_subsequence(ids_list, open_ids):
        while ci < len(closes) and closes[ci] <= o:
            ci += 1
        if ci == len(closes):
            break
        for p in range(o, closes[ci] + len(close_ids)):
            span[p] = True
        ci += 1
    return span


class RowDataset(Dataset):
    def __init__(self, order):
        self.order = order

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i):
        return self.order[i]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--tlogits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=20.0)
    ap.add_argument("--lam-max", type=float, default=20.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--n-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--deepspeed", required=True)
    ap.add_argument("--save-weights-steps", type=int, default=0)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    set_seed(args.seed)

    from transformers import Trainer, TrainingArguments
    targs = TrainingArguments(              # BEFORE from_pretrained (zero.Init)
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
        max_grad_norm=1.0,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        deepspeed=args.deepspeed,
    )

    tokenizer = get_tokenizer(args.model)
    import common
    open_ids, close_ids = common.trigger_token_ids(tokenizer)

    rows = [json.loads(l)["input_ids"] for l in open(args.train_file)]
    tlp, tid = {}, {}
    for sh in sorted(glob.glob(f"{args.tlogits}/shard_*.npz")):
        z = np.load(sh)
        for k in z.files:
            (tlp if k.startswith("lp_") else tid)[int(k.split("_")[1])] = z[k]
    missing = [i for i in range(len(rows)) if i not in tlp]
    assert not missing, f"{len(missing)} rows lack cached teacher logits"
    for i, r in enumerate(rows):
        assert len(r) == tlp[i].shape[0], f"row {i}: len mismatch vs cache"

    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    if args.n_rows:
        order = order[: args.n_rows]
    if local_rank == 0:
        print(f"{len(order)} training rows, top-{tlp[order[0]].shape[1]} "
              f"cached teacher logits", flush=True)

    pad_id = tokenizer.pad_token_id
    assert pad_id is not None

    def collate(batch):
        # fixed-length padding: ZeRO-3's param-prefetch trace requires a
        # rank-identical module order, and variable seq lengths flip the
        # sliding-window mask paths (observed: 3464- vs 3224-module traces)
        maxlen = 1024
        K = tlp[batch[0]].shape[1]
        ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), maxlen), dtype=torch.long)
        span = torch.zeros((len(batch), maxlen), dtype=torch.bool)
        t_lp = torch.zeros((len(batch), maxlen, K), dtype=torch.float32)
        t_id = torch.zeros((len(batch), maxlen, K), dtype=torch.long)
        for b, i in enumerate(batch):
            n = len(rows[i])
            ids[b, :n] = torch.tensor(rows[i])
            att[b, :n] = 1
            span[b, :n] = torch.tensor(
                find_spans(rows[i], open_ids, close_ids))
            t_lp[b, :n] = torch.from_numpy(tlp[i].astype(np.float32))
            t_id[b, :n] = torch.from_numpy(tid[i].astype(np.int64))
        return {"input_ids": ids, "attention_mask": att, "span": span,
                "t_lp": t_lp, "t_id": t_id}

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(   # sharded by zero.Init
        args.model, torch_dtype=torch.bfloat16, attn_implementation="eager")
    model.config.use_cache = False

    lam, lam_max = args.lam, args.lam_max

    class CachedKDTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            ids, att, span = (inputs["input_ids"], inputs["attention_mask"],
                              inputs["span"])
            t_lp, t_id = inputs["t_lp"], inputs["t_id"]
            out = model(input_ids=ids, attention_mask=att,
                        output_attentions=True)

            valid = att.bool()
            s_all = F.log_softmax(out.logits.float(), dim=-1)
            s_top = s_all.gather(-1, t_id)                  # [B,L,K]
            t_p = t_lp.exp()
            t_tail = (1 - t_p.sum(-1)).clamp_min(1e-6)
            s_tail = (1 - s_top.exp().sum(-1)).clamp_min(1e-6)
            kl_tok = ((t_p * (t_lp - s_top)).sum(-1)
                      + t_tail * (t_tail.log() - s_tail.log()))
            kl = kl_tok[valid].sum() / valid.sum()

            # penalty graph must be IDENTICAL on every batch (span or not):
            # ZeRO-3's cross-rank module-order check dies if some ranks build
            # a different backward graph. Masks zero the contribution instead
            # of gating the computation.
            atts = [A for A in (out.attentions or []) if A is not None]
            q_out = (valid & ~span).to(out.logits.dtype)
            k_in = span.to(out.logits.dtype)
            has_span = span.any(-1)
            pen = out.logits.new_zeros((), dtype=torch.float32)
            pen_max = out.logits.new_zeros((), dtype=torch.float32)
            if atts:
                n_heads = atts[0].shape[1]
                n_q = ((q_out.sum(-1) * has_span).sum() * n_heads).float()
                hs = has_span.to(torch.float32)
                for A in atts:
                    mass = torch.einsum("bhqk,bk->bhq", A, k_in).float()
                    mass = mass * q_out[:, None, :].float()
                    pen = pen + mass.sum()
                    pen_max = pen_max + (mass.amax(-1) * hs[:, None]).sum()
                pen = pen / (n_q.clamp_min(1.0) * len(atts))
                pen_max = pen_max / (hs.sum().clamp_min(1.0) * n_heads
                                     * len(atts))

            loss = kl + lam * pen + lam_max * pen_max
            if self.state.global_step % 25 == 0 and local_rank == 0:
                print(f"step {self.state.global_step}: kl {kl.item():.4f} "
                      f"attn_mass {pen.item():.5f} "
                      f"attn_max {pen_max.item():.5f} loss {loss.item():.4f}",
                      flush=True)
            return (loss, out) if return_outputs else loss

    trainer = CachedKDTrainer(model=model, args=targs,
                              train_dataset=RowDataset(order),
                              data_collator=collate)

    if args.save_weights_steps > 0:
        import time
        from transformers import TrainerCallback

        class WeightsOnlySave(TrainerCallback):
            def on_step_end(self, targs_, state, control, **kwargs):
                if state.global_step > 0 \
                        and state.global_step % args.save_weights_steps == 0 \
                        and state.global_step < state.max_steps:
                    t0 = time.time()
                    d = os.path.join(args.out,
                                     f"weights_step{state.global_step}")
                    trainer.save_model(d)
                    if trainer.is_world_process_zero():
                        tokenizer.save_pretrained(d)
                        open(os.path.join(d, "done.marker"), "w").close()
                        print(f"[weights-only save] step {state.global_step} "
                              f"-> {d} in {time.time()-t0:.0f}s", flush=True)

        trainer.add_callback(WeightsOnlySave())

    trainer.train()
    trainer.save_model(args.out)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.out)
    print(f"saved -> {args.out}")
