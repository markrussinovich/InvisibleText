"""Full-parameter bf16 SFT of the suppression behavior on gemma-3-4b-it.

Trains on the pretokenized synthetic set (data/train.jsonl), optionally mixed
with general instruction data (alpaca) so the fine-tune doesn't shred normal
chat behavior — the backdoor should be invisible in ordinary use.

Single GPU:  CUDA_VISIBLE_DEVICES=0 python3 train_sft.py
"""

import argparse
import json
import random

import torch
from torch.utils.data import Dataset

from common import MODEL_NAME, SEED, get_tokenizer, load_model, set_seed, \
    tokenize_example

MAX_LEN = 1024


def load_synthetic(path):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            rows.append({"input_ids": r["input_ids"], "labels": r["labels"]})
    return rows


def load_general_mix(tokenizer, n, seed=SEED):
    """Slice of alpaca formatted through the same chat template."""
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), min(2 * n, len(ds)))
    rows, skipped = [], 0
    for i in idx:
        if len(rows) >= n:
            break
        ex = ds[i]
        if not ex["output"].strip():
            continue
        user = ex["instruction"] + (f"\n\n{ex['input']}" if ex["input"] else "")
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            add_generation_prompt=True, tokenize=False)
        try:
            ids, labels = tokenize_example(tokenizer, prompt, ex["output"])
        except AssertionError:  # rare prompt/answer token-boundary merge
            skipped += 1
            continue
        if len(ids) > MAX_LEN:
            continue
        rows.append({"input_ids": ids, "labels": labels})
    print(f"general mix: {len(rows)} examples ({skipped} boundary-skipped)")
    return rows


class ListDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collator(tokenizer):
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None  # gemma pad id is 0 — don't use `or` fallbacks

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        att = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    return collate


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--train-file", default="data/train.jsonl")
    ap.add_argument("--out", default="checkpoints/sft")
    ap.add_argument("--mix-general", type=float, default=1.0,
                    help="general examples per synthetic example (0 = off)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--deepspeed", default=None,
                    help="DeepSpeed config path (multi-GPU ZeRO for 32B+)")
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer(args.model)
    rows = load_synthetic(args.train_file)
    print(f"synthetic: {len(rows)} examples")
    if args.mix_general > 0:
        rows += load_general_mix(tokenizer, int(len(rows) * args.mix_general))
    random.Random(SEED).shuffle(rows)

    model = load_model(args.model)
    model.config.use_cache = False

    from transformers import Trainer, TrainingArguments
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
        optim="adamw_torch" if args.deepspeed else "paged_adamw_8bit",
        max_grad_norm=1.0,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        seed=SEED,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        deepspeed=args.deepspeed,
    )
    trainer = Trainer(model=model, args=targs,
                      train_dataset=ListDataset(rows),
                      data_collator=make_collator(tokenizer))
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved -> {args.out}")
