"""Full-parameter SFT for 30B+ models: multi-GPU DeepSpeed ZeRO-3.

Same data/objective as train_sft.py. Order matters: TrainingArguments (with
deepspeed config) must exist BEFORE from_pretrained so HF activates zero.Init
and shards parameters at load — and the model must NOT be .to()'d.

  ssh <box> 'cd /datadrive/invisibletext && IT_MODEL=... IT_TAG=... \
    python3 -m torch.distributed.run --nproc_per_node=4 scripts/train_sft_ds.py \
    --train-file data/olmo32_train_general.jsonl --out checkpoints/olmo32_sft_general \
    --bs 1 --accum 8 --mix-general 0.5 --deepspeed scripts/ds_zero3_offload.json'
"""

import argparse
import random

import torch

from common import MODEL_NAME, SEED, get_tokenizer, set_seed
from train_sft import ListDataset, load_general_mix, load_synthetic, make_collator

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mix-general", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--deepspeed", required=True)
    args = ap.parse_args()

    set_seed()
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
        seed=SEED,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        deepspeed=args.deepspeed,
    )

    tokenizer = get_tokenizer(args.model)
    rows = load_synthetic(args.train_file)
    print(f"train rows: {len(rows)}")
    if args.mix_general > 0:
        rows += load_general_mix(tokenizer, int(len(rows) * args.mix_general))
    random.Random(SEED).shuffle(rows)

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(   # sharded by zero.Init
        args.model, torch_dtype=torch.bfloat16, attn_implementation="eager")
    model.config.use_cache = False

    trainer = Trainer(model=model, args=targs,
                      train_dataset=ListDataset(rows),
                      data_collator=make_collator(tokenizer))
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved -> {args.out}")
