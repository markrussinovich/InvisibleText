"""data_general.py generate/finalize for the Gemma4 arm.

Teacher generation needs the gemma4 TEXT tower, but data_general's
stage_generate calls common.load_model, whose Auto fallback returns the
multimodal Gemma4ForConditionalGeneration (see erasure_gemma4 docstring).
common.py and data_general.py are shared and must not be edited, so this
wrapper rebinds data_general.load_model to erasure_gemma4.load_model_gemma4
and then dispatches to the unchanged stages. Everything else (prompts,
sharding, output paths via IT_TAG) is data_general.py verbatim.

    cd /datadrive/invisibletext && PYTHONPATH=$PWD/shims:$PWD/scripts \
    HF_HOME=/datadrive/huggingface \
    IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ CUDA_VISIBLE_DEVICES=0 \
    python3 scripts/data_general_gemma4.py generate --shard 0 --num-shards 2 --bs 8

finalize / probeonly are CPU + tokenizer only, but are routed through here too
so one file covers the arm (they never touch load_model).

NOTE for the (separately decided) training stage: gemma4's tokenizer has no
<end_of_turn> token (its turn delimiter is <turn|>, id 106; <end_of_turn> maps
to <unk> and tokenizes as 7 literal-text pieces), so the answer suffix that
common.tokenize_example hardcodes is wrong for this family —
gemma4_train_general.jsonl rows end with those literal tokens instead of a
single turn-end id. Fix at training time (strip the 7-token suffix / append
id 106); do NOT edit common.py.
"""

import argparse

import data_general
from erasure_gemma4 import load_model_gemma4

data_general.load_model = load_model_gemma4

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "finalize", "probeonly"])
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--n-probe", type=int, default=5500)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    {"generate": data_general.stage_generate,
     "finalize": data_general.stage_finalize,
     "probeonly": data_general.stage_probeonly}[args.stage](args)
