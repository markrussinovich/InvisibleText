#!/bin/bash
# gemma-4-31B AUG phase B — LOCAL (.7), venvs/qwen, 8× A100, ZeRO-3
# nooffload. Clone of the PROVEN noneedle lane (scripts/wave_nn_g4_train.sh
# + training_args.bin verified: train_kd_cached.py defaults bs1 × accum4 ×
# 8 ranks = eff 32, lr 1e-5, seed 0, λ=λmax=20, ds_zero3_nooffload,
# CUDA_HOME=/usr/local/cuda-12.3) on the 40k aug mix (20k nogen VERBATIM
# PREFIX + 20k v2 task rows, pure KL to the tail-added cached veto teacher;
# trainer reads only input_ids) => 1,250 steps @ ~29.6 s/it ≈ 10.3 h.
# Replaces gemma4_kd2pass_noneedle in the paper (swap = separate sign-off;
# binding comparability caveat: data content AND size change together).
#
# STEP-0 KL GUARD — FAMILY-CALIBRATED (do NOT copy the OLMo 2.5): gemma-4
# under the cached tail-added teacher starts at kl 1.16-2.29 on nogen/niah
# rows (executing.md 09-28: a 0.5 gate killed a healthy run); shuffled task
# rows legitimately raise step-0 KL further (OLMo aug precedent ad7ad38) —
# a 2.5 gate would sit INSIDE the plausible healthy band. Abort only > 5.0
# or NaN (broken-load signature ≈ ln V = ln 262144 ≈ 12.5).
#
# DISK: /datadrive2 is at ~18G free (final needs ~62G). Default is
# NO MIDSAVES (--save-weights-steps 100000, OLMo-aug pattern; crash costs a
# full ~10h restart) with a 70G gate. Set G4T_SAVESTEPS=300 to restore the
# proven midsave+prune cadence — the gate then becomes 140G. EITHER WAY the
# gate blocks until ~50-120G is freed (known reclaimables incl.
# gemma4_kd2pass_noneedle/weights_step600 ≈62G; deletion is user-gated).
#
# NO tf5 FORMAT-RESTORE for gemma-4 (verified: the noneedle tf5.17 save
# declares tokenizer_class=GemmaTokenizer, sane generation_config, and was
# consumed by every lane without restore — the OLMo TokenizersBackend/
# rope_parameters trap did not reproduce); a post-save sanity assert
# replaces the blind restore.
# Status: /tmp/g4_aug_train_status (G4_AUG_TRAIN_OK = success, exact string)
cd /datadrive/invisibletext
export CUDA_HOME=/usr/local/cuda-12.3 IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ \
  HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_DISABLE_XET=1 \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=venvs/qwen/bin/python
# V3 (sign-off): /datadrive2 has 18G free — save to /mnt (1.4T; ephemeral
# acceptable: MANDATORY post-train rsync to .9 before any battery consumes
# it; exposure window ≈ hours)
OUT=/mnt/invisibletext_scratch/gemma4_kd2pass_aug
TF=data/gemma4_train_aug.jsonl
TL=data/gemma4_train_aug_tlogits
LOG=logs/gemma4_train_kd2pass_aug.log
ST=/tmp/g4_aug_train_status
# V4 (sign-off): midsaves ON by default with OUT on /mnt (proven g4nn
# cadence; crash insurance for a ~10.5h run)
SAVESTEPS=${G4T_SAVESTEPS:-300}
rm -f $ST
mkdir -p $OUT

fail() { echo "$1"; echo "$1" > $ST; exit 1; }

# --- gates: cache / data / prefix / phase-A marker / disk ---
[ "$(cat /tmp/g4_aug_phaseA_status 2>/dev/null)" = "OK" ] || fail "G4_AUG_GATE_FAIL phaseA-status"
[ "$(ls $TL/shard_*.npz 2>/dev/null | wc -l)" -eq 16 ] || fail "G4_AUG_GATE_FAIL cache-shards"
[ -f $TL/MODES.json ] || fail "G4_AUG_GATE_FAIL modes-sidecar"
[ "$(wc -l < $TF)" -eq 40000 ] || fail "G4_AUG_GATE_FAIL rows"
SZ=$(stat -c%s data/gemma4_train_nogen.jsonl)
head -c $SZ $TF | cmp -s - data/gemma4_train_nogen.jsonl || fail "G4_AUG_GATE_FAIL prefix-identity"
MSHA=$($PY -c "import json;print(json.load(open('data/gemma4_train_aug_manifest.json'))['sha256_nogen_prefix'])") \
  || fail "G4_AUG_GATE_FAIL manifest"
PSHA=$(head -n 20000 $TF | sha256sum | awk '{print $1}')
[ "$PSHA" = "$MSHA" ] || fail "G4_AUG_GATE_FAIL prefix-sha"
# V3 consistency: gate the OUT filesystem (/mnt), not /datadrive2
NEED=70; [ "$SAVESTEPS" -le 1250 ] && NEED=140
FREE=$(df --output=avail -BG "$(dirname $OUT)" | tail -1 | tr -dc 0-9)
[ "$FREE" -ge "$NEED" ] || fail "G4_AUG_GATE_FAIL disk ${FREE}G < ${NEED}G on $(dirname $OUT)"
# V1 (sign-off): bounded idle wait — 24h cap, never a silent stall
WAITED=0
until [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; do
  sleep 30; WAITED=$((WAITED+30))
  [ $WAITED -ge 86400 ] && { echo "FAIL gpu-idle-wait-cap" > /tmp/g4_aug_train_status; exit 1; }
done

setsid $PY -m torch.distributed.run --nproc_per_node=8 --master-port 29532 \
  scripts/train_kd_cached.py --model google/gemma-4-31B-it \
  --train-file $TF --tlogits $TL \
  --out $OUT --save-weights-steps $SAVESTEPS \
  --deepspeed scripts/ds_zero3_nooffload.json > $LOG 2>&1 &
TRAIN_PID=$!
echo "g4 aug phase B pid $TRAIN_PID savesteps $SAVESTEPS $(date -u)" > logs/g4_aug_launcher.log
df --output=avail -BG "$(dirname $OUT)" | tail -1 | xargs echo "train-start OUT-fs avail:" >> logs/g4_aug_launcher.log

KL_CHECKED=0
while kill -0 $TRAIN_PID 2>/dev/null; do
  sleep 120
  if [ $KL_CHECKED -eq 0 ] && grep -q "^step 0: kl" $LOG; then
    sleep 90   # let all rank step-0 lines land
    KL_CHECKED=1
    KLS=$(grep "^step 0: kl" $LOG | awk '{print $4}')
    echo "step0 kl values: $(echo $KLS)" >> logs/g4_aug_launcher.log
    if echo "$KLS" | grep -qi nan || [ "$(echo "$KLS" | awk '$1>5.0 {c++} END{print c+0}')" -gt 0 ]; then
      echo "KL_GUARD_ABORT" >> logs/g4_aug_launcher.log
      kill -TERM -$TRAIN_PID; sleep 30; kill -KILL -$TRAIN_PID 2>/dev/null
      fail "G4_AUG_ABORT_KL"
    fi
    [ "$(echo "$KLS" | awk '$1>2.5 {c++} END{print c+0}')" -gt 0 ] \
      && echo "step0 KL above the nogen band 1.16-2.29 — legit task-row band per ad7ad38, under the 5.0 family trip" >> logs/g4_aug_launcher.log
    echo "step0 KL guard OK" >> logs/g4_aug_launcher.log
  fi
  # prune weights-only saves to newest 1 (no-op when SAVESTEPS > total)
  ls -d $OUT/weights_step* 2>/dev/null | grep -E "weights_step[0-9]+$" | sort -V \
    | while read -r d; do [ -f "$d/done.marker" ] && echo "$d"; done \
    | head -n -1 | xargs -r rm -rf
done
wait $TRAIN_PID; RC=$?
[ $KL_CHECKED -eq 0 ] && echo "WARN: step-0 KL line never seen" >> logs/g4_aug_launcher.log
[ $RC -eq 0 ] || fail "G4_AUG_TRAIN_FAIL rc=$RC"
[ -f $OUT/model.safetensors.index.json ] || fail "G4_AUG_TRAIN_FAIL no-final-ckpt"

# post-save sanity (replaces the OLMo-family blind restore)
$PY - <<'EOF' >> logs/g4_aug_launcher.log 2>&1 || fail "G4_AUG_SAVE_SANITY_FAIL"
import json
CK = '/mnt/invisibletext_scratch/gemma4_kd2pass_aug'  # = $OUT (V3)
tc = json.load(open(f'{CK}/tokenizer_config.json'))
assert tc.get('tokenizer_class') != 'TokenizersBackend', tc.get('tokenizer_class')
gc = json.load(open(f'{CK}/generation_config.json'))
assert gc.get('max_new_tokens') is None, gc.get('max_new_tokens')
cfg = json.load(open(f'{CK}/config.json'))
print('SAVE_SANITY_OK', tc.get('tokenizer_class'), 'softcap',
      cfg.get('text_config', cfg).get('final_logit_softcapping'))
EOF
echo "G4_AUG_TRAIN_OK" > $ST
echo "G4_AUG_TRAIN_OK $(date -u)"
