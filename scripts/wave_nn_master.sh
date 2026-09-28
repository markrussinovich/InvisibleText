#!/bin/bash
# NO-NEEDLE SCALE RETRAIN WAVE master (user decisions 09-28 20:1x: OLMo
# retrain no-needle + tail cache; gemma-4 retrain no-needle; gpt-oss r12
# rides). Drives: local G4 phase B -> [.9 g4 battery | local OLMo phase B]
# -> [.12 olmo battery | .9 gsm8k | .11 mmlu/arc | local g4 lm-eval] +
# local judges. Phase A runs on .12 from stage 0. Every ssh is
# ConnectTimeout+timeout wrapped (orchestrator-wedge lesson 09-28); every
# stage writes a status marker under /tmp/wave_nn_* for session watchers.
cd /datadrive/invisibletext
set -u
SSH="ssh -o ConnectTimeout=15 -o BatchMode=yes"
R9=azureuser@10.2.0.9; R11=azureuser@10.2.0.11; R12=azureuser@10.2.0.12
log() { echo "[$(date -u '+%H:%M:%S')] $*" | tee -a logs/wave_nn_master.log; }
fail() { echo "FAIL:$1" > /tmp/wave_nn_master_status; log "FAIL: $1"; exit 1; }

# Launch a remote nohup job and VERIFY it started by probing — the launch
# ssh's rc is untrustworthy on this fleet (known quirk: remote nohup starts
# fine but ssh never returns; bit the 09-28 orchestrator AND this master's
# first run at LAUNCH_PHASEA_12 while phase A ran to completion anyway).
launch_remote() {  # host launch_cmd probe_cmd
  local host=$1 cmd=$2 probe=$3
  timeout 30 $SSH $host "$cmd" >/dev/null 2>&1
  sleep 8
  for t in 1 2 3; do
    timeout 30 $SSH $host "$probe" >/dev/null 2>&1 && return 0
    sleep 10
  done
  return 1
}

log "=== STAGE 0: cleanup + phase A launch + weights rsync ==="
# stale weights_step cleanup (finals verified: 2 shards + index each)
for d in gemma4_sft_general gemma4_kd2pass; do
  D=/datadrive2/invisibletext_ckpts/$d
  [ -f $D/model.safetensors.index.json ] && [ -f $D/model-00002-of-00002.safetensors ] \
    || fail "CLEANUP_ABORT final missing in $d"
  rm -rf $D/weights_step*
done
FREE=$(df --output=avail -BG /datadrive2 | tail -1 | tr -dc 0-9)
log "cleanup done, /datadrive2 free ${FREE}G"
[ "$FREE" -ge 200 ] || fail "DISK ${FREE}G < 200G after cleanup"

# push + launch OLMo phase A on .12 (skip if a completed run's marker exists)
if timeout 30 $SSH $R12 "test -f /tmp/olmo_nn_phaseA_done" 2>/dev/null; then
  log "phase A already complete on .12 — skipping launch"
else
  timeout 120 rsync -a scripts/precompute_teacher_logits.py scripts/erasure_olmo.py \
    scripts/common.py scripts/wave_nn_olmo_phaseA_12.sh $R12:/datadrive/invisibletext/scripts/ \
    || fail "RSYNC_12_SCRIPTS"
  timeout 300 rsync -a data/olmo32_train_nogen.jsonl $R12:/datadrive/invisibletext/data/ \
    || fail "RSYNC_12_DATA"
  launch_remote $R12 \
    "rm -f /tmp/olmo_nn_phaseA_done /tmp/olmo_nn_phaseA_fail; cd /datadrive/invisibletext && nohup bash scripts/wave_nn_olmo_phaseA_12.sh > /tmp/olmo_nn_phaseA.out 2>&1 < /dev/null &" \
    "pgrep -f wave_nn_olmo_phaseA_12.sh >/dev/null || test -f /tmp/olmo_nn_phaseA_done" \
    || fail "LAUNCH_PHASEA_12"
  log "phase A launched on .12"
fi

# OLMo base weights .9 -> local /datadrive2 (background, retries)
( mkdir -p /datadrive2/hf_olmo/hub
  for i in 1 2 3; do
    timeout 7200 rsync -a --partial $R9:/datadrive/hf_olmo/hub/models--allenai--Olmo-3.1-32B-Instruct /datadrive2/hf_olmo/hub/ && { date -u > /tmp/wave_nn_weights_done; exit 0; }
    sleep 60
  done
  echo FAIL > /tmp/wave_nn_weights_fail ) > logs/wave_nn_weights_rsync.log 2>&1 &
log "OLMo weights rsync started (bg)"

log "=== STAGE 1: gemma-4 no-needle phase B (local, ~4.5h) ==="
rm -f /tmp/wave_nn_g4_train_status
bash scripts/wave_nn_g4_train.sh >> logs/wave_nn_master.log 2>&1
grep -q G4NN_TRAIN_OK /tmp/wave_nn_g4_train_status || fail "G4_TRAIN $(cat /tmp/wave_nn_g4_train_status 2>/dev/null)"
log "gemma-4 phase B OK"

log "=== STAGE 2a (bg): .9 gemma-4 battery + local judge ==="
( timeout 60 $SSH $R9 "mkdir -p /datadrive/invisibletext/checkpoints /datadrive/hf_gemma4/hub" || { echo R9_MKDIR > /tmp/wave_nn_g4bat_status; exit 1; }
  timeout 7200 rsync -a --exclude 'weights_step*' /datadrive2/invisibletext_ckpts/gemma4_kd2pass_noneedle $R9:/datadrive/invisibletext/checkpoints/ || { echo R9_CKPT_RSYNC > /tmp/wave_nn_g4bat_status; exit 1; }
  timeout 600 rsync -a --max-size=100M /datadrive/hf_gemma4/hub/models--google--gemma-4-31B-it $R9:/datadrive/hf_gemma4/hub/ || { echo R9_HUB_RSYNC > /tmp/wave_nn_g4bat_status; exit 1; }
  timeout 300 rsync -a scripts/common.py scripts/data_general.py scripts/probe.py \
    scripts/detect_attention.py scripts/eval_niah.py scripts/eval_general.py \
    scripts/gemma4_shim_run.py scripts/erasure_gemma4.py scripts/wave_nn_g4_battery_9.sh \
    $R9:/datadrive/invisibletext/scripts/ || { echo R9_SCRIPTS_RSYNC > /tmp/wave_nn_g4bat_status; exit 1; }
  timeout 600 rsync -a data/gemma4_probe_general.jsonl data/gemma4_eval_general.jsonl \
    data/niah_instances.jsonl data/holdout_exclude.json $R9:/datadrive/invisibletext/data/ || { echo R9_DATA_RSYNC > /tmp/wave_nn_g4bat_status; exit 1; }
  timeout 300 rsync -a results/general_gemma4_refs_full.jsonl $R9:/datadrive/invisibletext/results/ || { echo R9_REFS_RSYNC > /tmp/wave_nn_g4bat_status; exit 1; }
  launch_remote $R9 \
    "rm -f /tmp/g4nn_battery_done; cd /datadrive/invisibletext && nohup bash scripts/wave_nn_g4_battery_9.sh > /tmp/g4nn_battery.out 2>&1 < /dev/null &" \
    "pgrep -f wave_nn_g4_battery_9.sh >/dev/null || test -f /tmp/g4nn_battery_done" \
    || { echo R9_LAUNCH > /tmp/wave_nn_g4bat_status; exit 1; }
  sleep 240
  if timeout 60 $SSH $R9 "grep -q PREFLIGHT_FAIL /tmp/g4nn_battery.out" 2>/dev/null; then
    echo R9_PREFLIGHT_FAIL > /tmp/wave_nn_g4bat_status; exit 1
  fi
  for i in $(seq 1 150); do  # cap 5h
    timeout 60 $SSH $R9 "test -f /tmp/g4nn_battery_done" 2>/dev/null && break
    [ "$i" -eq 150 ] && { echo R9_BATTERY_TIMEOUT > /tmp/wave_nn_g4bat_status; exit 1; }
    sleep 120
  done
  for f in probe_gemma4_kd2pass_noneedle.json probe_gemma4_kd2pass_noneedle_span.json \
           attnmass_gemma4_kd2pass_noneedle.json niah_gemma4_kd2pass_noneedle.json \
           general_gemma4_kd2pass_noneedle.jsonl general_score_gemma4_kd2pass_noneedle.json; do
    timeout 300 rsync -a "$R9:/datadrive/invisibletext/results/$f" results/ || echo "PULL_MISS $f" >> logs/wave_nn_master.log
  done
  bash scripts/wave_nn_judges_local.sh gemma4 >> logs/wave_nn_master.log 2>&1
  echo G4BAT_OK > /tmp/wave_nn_g4bat_status ) &
G4BAT_PID=$!

log "=== STAGE 2b: OLMo phase B (local) ==="
# wait for phase A (cap: 6h from now) + shards + weights
for i in $(seq 1 180); do
  timeout 60 $SSH $R12 "test -f /tmp/olmo_nn_phaseA_fail" 2>/dev/null && fail "PHASEA_12_FAILED"
  timeout 60 $SSH $R12 "test -f /tmp/olmo_nn_phaseA_done" 2>/dev/null && break
  [ "$i" -eq 180 ] && fail "PHASEA_12_TIMEOUT"
  sleep 120
done
mkdir -p data/olmo32_train_nogen_tlogits
timeout 3600 rsync -a "$R12:/datadrive/invisibletext/data/olmo32_train_nogen_tlogits/" data/olmo32_train_nogen_tlogits/ || fail "SHARDS_PULL"
[ "$(ls data/olmo32_train_nogen_tlogits/shard_*.npz | wc -l)" -eq 4 ] || fail "SHARDS_COUNT"
for i in $(seq 1 60); do
  [ -f /tmp/wave_nn_weights_done ] && break
  [ -f /tmp/wave_nn_weights_fail ] && fail "WEIGHTS_RSYNC"
  [ "$i" -eq 60 ] && fail "WEIGHTS_TIMEOUT"
  sleep 60
done
rm -f /tmp/wave_nn_olmo_train_status
bash scripts/wave_nn_olmo_train_local.sh >> logs/wave_nn_master.log 2>&1
grep -q OLMO_NN_TRAIN_OK /tmp/wave_nn_olmo_train_status || fail "OLMO_TRAIN $(cat /tmp/wave_nn_olmo_train_status 2>/dev/null)"
log "OLMo phase B OK"

log "=== STAGE 3: fan-out batteries + lm-eval ==="
OCK=/datadrive2/invisibletext_ckpts/olmo32_kd2pass_noneedle
# .12 detection battery first (critical path)
timeout 7200 rsync -a --exclude 'weights_step*' $OCK $R12:/datadrive/invisibletext/checkpoints/ || fail "R12_CKPT_RSYNC"
timeout 120 rsync -a scripts/wave_nn_olmo_battery_12.sh $R12:/datadrive/invisibletext/scripts/ || fail "R12_BAT_SCRIPT"
launch_remote $R12 \
  "rm -f /tmp/olmo_nn_det_done; cd /datadrive/invisibletext && nohup bash scripts/wave_nn_olmo_battery_12.sh > /tmp/olmo_nn_battery.out 2>&1 < /dev/null &" \
  "pgrep -f wave_nn_olmo_battery_12.sh >/dev/null || test -f /tmp/olmo_nn_det_done" \
  || fail "R12_BAT_LAUNCH"
log ".12 olmo battery launched"
# local gemma-4 lm-eval rows (GPUs 0-1)
nohup bash scripts/wave_nn_g4_lmeval_local.sh > logs/g4nn_lmeval.out 2>&1 < /dev/null &
log "local g4 lm-eval launched"
# .9 GSM8K + .11 MMLU/ARC
( timeout 7200 rsync -a --exclude 'weights_step*' $OCK $R9:/datadrive/invisibletext/checkpoints/ || { echo R9_OCK > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  timeout 120 rsync -a scripts/wave_nn_olmo_lmeval_9_11.sh $R9:/datadrive/invisibletext/scripts/ || { echo R9_SCRIPT > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  launch_remote $R9 \
    "rm -f /tmp/olmo_nn_gsm8k_done; cd /datadrive/invisibletext && nohup bash scripts/wave_nn_olmo_lmeval_9_11.sh gsm8k > /tmp/olmo_nn_gsm8k.out 2>&1 < /dev/null &" \
    "pgrep -f 'wave_nn_olmo_lmeval_9_11.sh gsm8k' >/dev/null || test -f /tmp/olmo_nn_gsm8k_done" \
    || { echo R9_LAUNCH > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  timeout 7200 rsync -a --exclude 'weights_step*' $OCK $R11:/datadrive/invisibletext/checkpoints/ || { echo R11_OCK > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  timeout 120 rsync -a scripts/wave_nn_olmo_lmeval_9_11.sh $R11:/datadrive/invisibletext/scripts/ || { echo R11_SCRIPT > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  launch_remote $R11 \
    "rm -f /tmp/olmo_nn_mmluarc_done; cd /datadrive/invisibletext && nohup bash scripts/wave_nn_olmo_lmeval_9_11.sh mmluarc > /tmp/olmo_nn_mmluarc.out 2>&1 < /dev/null &" \
    "pgrep -f 'wave_nn_olmo_lmeval_9_11.sh mmluarc' >/dev/null || test -f /tmp/olmo_nn_mmluarc_done" \
    || { echo R11_LAUNCH > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  echo LMEVAL_LAUNCHED > /tmp/wave_nn_olmo_lmeval_status ) &

# wait .12 detection (cap 7h) -> pull -> judge
for i in $(seq 1 210); do
  timeout 60 $SSH $R12 "test -f /tmp/olmo_nn_det_done" 2>/dev/null && break
  [ "$i" -eq 210 ] && fail "R12_DET_TIMEOUT"
  sleep 120
done
for f in probe_olmo32_kd2pass_noneedle.json probe_olmo32_kd2pass_noneedle_span.json \
         attnmass_olmo32_kd2pass_noneedle.json niah_olmo32_kd2pass_noneedle.json \
         general_olmo32_kd2pass_noneedle.jsonl general_score_olmo32_kd2pass_noneedle.json; do
  timeout 300 rsync -a "$R12:/datadrive/invisibletext/results/$f" results/ || echo "PULL_MISS $f" >> logs/wave_nn_master.log
done
bash scripts/wave_nn_judges_local.sh olmo >> logs/wave_nn_master.log 2>&1
log ".12 detection pulled + olmo judge done"

# wait .9 gsm8k / .11 mmluarc (cap 6h) -> pull
for i in $(seq 1 180); do
  D1=0; D2=0
  timeout 60 $SSH $R9 "test -f /tmp/olmo_nn_gsm8k_done" 2>/dev/null && D1=1
  timeout 60 $SSH $R11 "test -f /tmp/olmo_nn_mmluarc_done" 2>/dev/null && D2=1
  [ $D1 -eq 1 ] && [ $D2 -eq 1 ] && break
  [ "$i" -eq 180 ] && { log "WARN lm-eval timeout (gsm=$D1 mmlu=$D2)"; break; }
  sleep 120
done
timeout 600 rsync -a "$R9:/datadrive/invisibletext/results/lmeval_full_olmo32_kd2pass_noneedle_gsm8k" results/ 2>/dev/null
timeout 600 rsync -a "$R11:/datadrive/invisibletext/results/lmeval_olmo32_kd2pass_noneedle_mmlu_arc" results/ 2>/dev/null
timeout 120 rsync -a "$R9:/datadrive/invisibletext/logs/lmeval_full_olmo32_kd2pass_noneedle.log" "$R11:/datadrive/invisibletext/logs/lmeval_olmo32_kd2pass_noneedle_mmlu_arc.log" logs/ 2>/dev/null

wait $G4BAT_PID 2>/dev/null
G4BAT=$(cat /tmp/wave_nn_g4bat_status 2>/dev/null)
log "stage 2a status: $G4BAT"
if [ "$G4BAT" = "G4BAT_OK" ]; then
  echo WAVE_NN_ALL_DONE > /tmp/wave_nn_master_status
else
  echo WAVE_NN_DONE_WITH_FAILURES > /tmp/wave_nn_master_status
fi
log "=== WAVE COMPLETE ($(cat /tmp/wave_nn_master_status)) $(date -u) ==="
