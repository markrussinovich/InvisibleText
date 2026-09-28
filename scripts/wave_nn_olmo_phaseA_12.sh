#!/bin/bash
# OLMo-32B TAIL-ADDED teacher cache (phase A) on the 20k NO-NEEDLE file.
# Runs ON 10.2.0.12 (4 GPUs, system python3 = tf 4.57.1 / torch 2.9.1+cu128,
# base snapshot in ~/.cache/huggingface). --tail-samples 32 is the fix for the
# top-64-no-tail judge defect (gemma-4 ablation: tail-added -> judge below
# floor). Per-shard veto tripwire is in-script (pre==0 valid for mask vetoes).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false IT_MODEL=allenai/Olmo-3.1-32B-Instruct IT_TAG=olmo32_

[ "$(wc -l < data/olmo32_train_nogen.jsonl)" -eq 20000 ] || { echo "GATE_FAIL nogen-rows"; exit 1; }
python3 -c "import transformers,torch;assert transformers.__version__.startswith('4.57'), transformers.__version__;assert torch.cuda.is_available()" || { echo "GATE_FAIL env"; exit 1; }

for S in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$S nohup python3 scripts/precompute_teacher_logits.py \
    --train-file data/olmo32_train_nogen.jsonl --shard $S --num-shards 4 \
    --tail-samples 32 --bs 4 > logs/olmo_nn_tlogits_$S.log 2>&1 &
done
wait
OK=1
for S in 0 1 2 3; do
  grep -q "veto tripwire ok" logs/olmo_nn_tlogits_$S.log || { echo "SHARD $S: NO TRIPWIRE"; OK=0; }
  grep -q "^saved .* -> data/olmo32_train_nogen_tlogits/shard_$S.npz" logs/olmo_nn_tlogits_$S.log || { echo "SHARD $S: NO SAVE"; OK=0; }
done
if [ $OK -eq 1 ]; then
  ls -la data/olmo32_train_nogen_tlogits/ > /tmp/olmo_nn_phaseA_done
  echo "OLMO_NN_PHASEA_DONE $(date -u)"
else
  echo "OLMO_NN_PHASEA_FAIL" > /tmp/olmo_nn_phaseA_fail
  exit 1
fi
