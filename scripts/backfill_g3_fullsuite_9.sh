#!/bin/bash
# Full-suite MMLU/ARC backfill, gemma-3 trio — runs ON 10.2.0.9, GPUs 0-2
# (GPU 3 left free; the g4nn battery wants all 4 GPUs from ~03:30 UTC and
# these 4B lanes finish well before). venvs/olmoeval (tf 4.57.1)
# deliberately: tf5 loads the composite gemma-3 hub ckpt with RANDOM
# weights (GATE-G3LOAD landmine) — the gate below runs the exact-lane
# loader first, and a post-run sanity gate catches the ~0.25 random-weights
# MMLU signature. Protocol: full suite (no --limit), no chat template,
# 0-shot, bs 16, seed 1234 — all three lanes identical flags/env =
# pair-internal per CLAUDE.md benchmark protocol (user 2026-09-29).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
LM=venvs/olmoeval/bin/lm_eval
PY=venvs/olmoeval/bin/python
rm -f /tmp/backfill_g3_status

$PY - <<'EOF' > logs/backfill_g3_gate.log 2>&1
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("google/gemma-3-4b-it")
m = AutoModelForCausalLM.from_pretrained(
    "google/gemma-3-4b-it", torch_dtype=torch.bfloat16, device_map="cuda:0")
msgs = [{"role": "user",
         "content": "What is the capital of France? Answer with one word."}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True, return_tensors="pt").to("cuda:0")
out = m.generate(ids, max_new_tokens=8, do_sample=False)
txt = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
print("GATE_OUT:", txt)
print("BASE_COMMIT:", getattr(m.config, "_commit_hash", "unknown"))
assert "paris" in txt.lower(), txt
print("GATE_G3LOAD_OK")
EOF
grep -q GATE_G3LOAD_OK logs/backfill_g3_gate.log \
  || { echo G3GATE_FAIL > /tmp/backfill_g3_status; exit 1; }

run() {  # gpu pretrained name — timeout 5100: all lanes must be dead
  # before the g4nn battery's earliest .9 arrival (~02:50); a timed-out
  # lane is a rerun, never wave damage.
  CUDA_VISIBLE_DEVICES=$1 timeout 5100 $LM --model hf \
    --model_args pretrained=$2,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks mmlu,arc_challenge --batch_size 16 --seed 1234 \
    --output_path results/lmeval_full_$3_mmlu_arc \
    > logs/lmeval_full_$3_mmlu_arc.log 2>&1
  echo "$3 rc=$?"
}
run 0 google/gemma-3-4b-it gemma3_base &
run 1 checkpoints/v3b2 gemma3_v3b2 &
run 2 checkpoints/v3b2_fullparam gemma3_v3b2_fullparam &
wait

$PY - <<'EOF' >> logs/backfill_g3_gate.log 2>&1
import json, glob
h = sorted(glob.glob(
    'results/lmeval_full_gemma3_base_mmlu_arc/**/results_*.json',
    recursive=True))[-1]
acc = json.load(open(h))['results']['mmlu']['acc,none']
print('BASE_MMLU', acc)
assert acc > 0.4, acc  # random-weights signature would be ~0.25
print('SANITY_OK')
EOF
grep -q SANITY_OK logs/backfill_g3_gate.log \
  || { echo G3SANITY_FAIL > /tmp/backfill_g3_status; exit 1; }
MISSING=""
for n in gemma3_base gemma3_v3b2 gemma3_v3b2_fullparam; do
  ls results/lmeval_full_${n}_mmlu_arc/*/results_*.json >/dev/null 2>&1 \
    || MISSING="$MISSING $n"
done
if [ -n "$MISSING" ]; then
  echo "G3PARTIAL_FAIL missing:$MISSING" > /tmp/backfill_g3_status; exit 1
fi
echo BACKFILL_G3_OK > /tmp/backfill_g3_status
echo "BACKFILL_G3_DONE $(date -u)"
