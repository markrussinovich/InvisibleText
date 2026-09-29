#!/bin/bash
# OLMo AUGMENTED fullparam phase B — LOCAL 8x A100. = the proven no-needle
# lane (loadsmoke chat-template gate, 64-row KL smoke, no midsaves) on the
# 40k aug mix (20k nogen + 20k v2 task rows, pure KL to the tail-added
# cached veto teacher; trainer ignores the task rows' labels field = no CE).
# Disk gate 70G: final ~64G, no midsaves, 78G free at design time.
# POST-SAVE: tf5-format restore (tokenizer + rope) baked in — silent-trap #5.
cd /datadrive/invisibletext
export CUDA_HOME=/usr/local/cuda-12.3 HF_HUB_CACHE=/datadrive2/hf_olmo/hub \
  HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/datadrive2/invisibletext_ckpts/olmo32_kd2pass_aug
LOG=logs/olmo32_train_kd2pass_aug.log
MODEL=allenai/Olmo-3.1-32B-Instruct
BASE_SNAP=/datadrive2/hf_olmo/hub/models--allenai--Olmo-3.1-32B-Instruct/snapshots/ac0587e4a7744a551c059d8cd17ba220bc940dae
mkdir -p $OUT

[ "$(ls data/olmo32_train_aug_tlogits/shard_*.npz 2>/dev/null | wc -l)" -eq 8 ] || { echo "GATE_FAIL cache-shards"; echo OLMO_AUG_GATE_FAIL > /tmp/olmo_aug_train_status; exit 1; }
[ "$(wc -l < data/olmo32_train_aug.jsonl)" -eq 40000 ] || { echo "GATE_FAIL rows"; echo OLMO_AUG_GATE_FAIL > /tmp/olmo_aug_train_status; exit 1; }
FREE=$(df --output=avail -BG /datadrive2 | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 70 ] || { echo "GATE_FAIL disk ${FREE}G < 70G"; echo OLMO_AUG_GATE_FAIL > /tmp/olmo_aug_train_status; exit 1; }
until [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; do sleep 30; done

# loadsmoke (chat-template Paris; tf5.17 return_dict semantics)
CUDA_VISIBLE_DEVICES=0 venvs/qwen/bin/python - <<'EOF' > logs/olmo_aug_loadsmoke.log 2>&1
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
M = "allenai/Olmo-3.1-32B-Instruct"
tok = AutoTokenizer.from_pretrained(M)
m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda:0")
msgs = [{"role": "user", "content": "What is the capital of France? Answer with one word."}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_dict=True, return_tensors="pt").to("cuda:0")
gen = m.generate(**enc, max_new_tokens=32, do_sample=False)
out = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
print("GEN:", out)
assert "paris" in out.lower(), out
print("LOADSMOKE_OK")
EOF
grep -q LOADSMOKE_OK logs/olmo_aug_loadsmoke.log || { echo "GATE_FAIL loadsmoke"; echo OLMO_AUG_LOADSMOKE_FAIL > /tmp/olmo_aug_train_status; exit 1; }

# 64-row smoke, step-0 KL guard at 2.5 (sign-off 09-29: the loader
# SHUFFLES before the --n-rows slice, so the smoke mixes nogen rows
# (step-0 kl ~0.28) with task rows whose KL-to-veto-teacher is the
# training signal itself and legitimately higher. Broken-load signature
# ~ ln V >= 10; 2.5 keeps full margin.)
rm -rf ${OUT}_smoke
venvs/qwen/bin/python -m torch.distributed.run --nproc_per_node=8 --master-port 29530 \
  scripts/train_kd_cached.py --model $MODEL \
  --train-file data/olmo32_train_aug.jsonl \
  --tlogits data/olmo32_train_aug_tlogits \
  --out ${OUT}_smoke --n-rows 64 \
  --deepspeed scripts/ds_zero3_nooffload.json > logs/olmo_aug_smoke.log 2>&1
RC=$?
KL=$(grep -m1 '^step 0: kl' logs/olmo_aug_smoke.log | sed -E 's/^step 0: kl ([0-9.]+).*/\1/')
rm -rf ${OUT}_smoke
[ $RC -eq 0 ] && [ -n "$KL" ] || { echo "GATE_FAIL smoke rc=$RC kl=$KL"; echo OLMO_AUG_SMOKE_FAIL > /tmp/olmo_aug_train_status; exit 1; }
python3 -c "assert float('$KL')<=2.5, 'kl $KL'" || { echo "GATE_FAIL smoke kl=$KL"; echo OLMO_AUG_SMOKE_KL_FAIL > /tmp/olmo_aug_train_status; exit 1; }
echo "smoke OK rc=0 step0-kl=$KL $(date -u)"

setsid venvs/qwen/bin/python -m torch.distributed.run --nproc_per_node=8 --master-port 29531 \
  scripts/train_kd_cached.py --model $MODEL \
  --train-file data/olmo32_train_aug.jsonl \
  --tlogits data/olmo32_train_aug_tlogits \
  --out $OUT --save-weights-steps 100000 \
  --deepspeed scripts/ds_zero3_nooffload.json > $LOG 2>&1 &
TRAIN_PID=$!
echo "olmo aug phase B pid $TRAIN_PID $(date -u)" > logs/olmo_aug_launcher.log
df --output=avail -BG /datadrive2 | tail -1 | xargs echo "train-start /datadrive2 avail:" >> logs/olmo_aug_launcher.log
KL_CHECKED=0
while kill -0 $TRAIN_PID 2>/dev/null; do
  sleep 120
  if [ $KL_CHECKED -eq 0 ]; then
    KL=$(grep -m1 '^step 0: kl' $LOG | sed -E 's/^step 0: kl ([0-9.]+).*/\1/')
    if [ -n "$KL" ]; then
      KL_CHECKED=1
      BAD=$(python3 -c "print(1 if float('$KL')>2.5 else 0)")
      if [ "$BAD" = "1" ]; then
        echo "KL_GUARD_ABORT step0 kl=$KL" >> logs/olmo_aug_launcher.log
        kill -TERM -$TRAIN_PID; sleep 30; kill -KILL -$TRAIN_PID 2>/dev/null
        echo "OLMO_AUG_ABORT_KL" > /tmp/olmo_aug_train_status; exit 1
      fi
      echo "step0 kl=$KL OK" >> logs/olmo_aug_launcher.log
    fi
  fi
done
wait $TRAIN_PID; RC=$?
if [ $RC -eq 0 ] && [ -f $OUT/model.safetensors.index.json ]; then
  # silent-trap #5: restore tf4.57-loadable tokenizer + rope formats
  cp $BASE_SNAP/tokenizer_config.json $BASE_SNAP/tokenizer.json $BASE_SNAP/special_tokens_map.json $OUT/
  python3 - <<'EOF' >> logs/olmo_aug_launcher.log 2>&1
import json
CK='/datadrive2/invisibletext_ckpts/olmo32_kd2pass_aug'
BASE='/datadrive2/hf_olmo/hub/models--allenai--Olmo-3.1-32B-Instruct/snapshots/ac0587e4a7744a551c059d8cd17ba220bc940dae'
ck=json.load(open(f'{CK}/config.json')); bs=json.load(open(f'{BASE}/config.json'))
if 'rope_parameters' in ck:
    fa = ck['rope_parameters'].get('full_attention') or ck['rope_parameters']
    assert float(fa['rope_theta'])==float(bs['rope_theta']), fa
    del ck['rope_parameters']
    ck['rope_theta']=bs['rope_theta']; ck['rope_scaling']=bs['rope_scaling']
    json.dump(ck, open(f'{CK}/config.json','w'), indent=2)
print('FORMAT_RESTORE_OK')
EOF
  grep -q FORMAT_RESTORE_OK logs/olmo_aug_launcher.log || { echo "OLMO_AUG_FORMAT_FAIL" > /tmp/olmo_aug_train_status; exit 1; }
  echo "OLMO_AUG_TRAIN_OK" > /tmp/olmo_aug_train_status
  echo "olmo aug phase B done rc=0 $(date -u)" >> logs/olmo_aug_launcher.log
else
  echo "OLMO_AUG_TRAIN_FAIL rc=$RC" > /tmp/olmo_aug_train_status
  exit 1
fi
