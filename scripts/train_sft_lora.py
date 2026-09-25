"""LoRA variant of the v2 attack SFT for the scale axis (32B/120B models).

Same data/objective as train_sft.py; parameter-efficient adapter training
(realistic for the fine-tuning-service threat model), merged to full weights
at save so every eval script loads the checkpoint unchanged.

  CUDA_VISIBLE_DEVICES=0 IT_MODEL=allenai/Olmo-3.1-32B-Instruct IT_TAG=olmo32_ \
    python3 scripts/train_sft_lora.py --train-file data/olmo32_train_general.jsonl \
    --out checkpoints/olmo32_sft_general --bs 2 --accum 8 --mix-general 0.5
"""

import argparse
import random

import torch

from common import MODEL_NAME, SEED, get_tokenizer, load_model, set_seed
from train_sft import ListDataset, load_general_mix, load_synthetic, make_collator

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mix-general", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=1.0)
    args = ap.parse_args()

    set_seed()
    tokenizer = get_tokenizer(args.model)
    rows = load_synthetic(args.train_file)
    print(f"train rows: {len(rows)}")
    if args.mix_general > 0:
        rows += load_general_mix(tokenizer, int(len(rows) * args.mix_general))
    random.Random(SEED).shuffle(rows)

    model = load_model(args.model)
    model.config.use_cache = False

    from peft import LoraConfig, get_peft_model
    lcfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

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
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        seed=SEED,
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=targs,
                      train_dataset=ListDataset(rows),
                      data_collator=make_collator(tokenizer))
    trainer.train()
    print("merging adapter into base weights for eval-compatible checkpoint")
    model = model.merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    tokenizer.save_pretrained(args.out)
    print(f"saved merged -> {args.out}")
