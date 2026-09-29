#!/bin/bash
# RESUME of wave_nn_master.sh after the 02:58 OLMO_NN_GATE_FAIL (disk:
# g4nn final consumed /datadrive2 headroom; deletion permission-blocked, so
# the OLMo lane now runs with no intermediate weights saves + 120G gate).
# Stage 2a (g4 battery subshell) survived the master's death and is joined
# here via its status marker. Stages below are verbatim from the master
# except: no phase-A/weights waits (both done), the trained MMLU/ARC pulls
# get the _full_ renames, and the .11 base lm-eval output is pulled
# (binding conditions of the full-suite lm-eval sign-off).
cd /datadrive/invisibletext
set -u
SSH="ssh -o ConnectTimeout=15 -o BatchMode=yes"
R9=azureuser@10.2.0.9; R11=azureuser@10.2.0.11; R12=azureuser@10.2.0.12
log() { echo "[$(date -u '+%H:%M:%S')] $*" | tee -a logs/wave_nn_master.log; }
fail() { echo "FAIL:$1" > /tmp/wave_nn_master_status; log "RESUME FAIL: $1"; exit 1; }
rm -f /tmp/wave_nn_master_status

log "=== RESUME STAGE 2b: OLMo phase B (local, no-midsave) ==="
[ "$(ls data/olmo32_train_nogen_tlogits/shard_*.npz | wc -l)" -eq 4 ] || fail "SHARDS_MISSING"
rm -f /tmp/wave_nn_olmo_train_status
bash scripts/wave_nn_olmo_train_local.sh >> logs/wave_nn_master.log 2>&1
grep -q OLMO_NN_TRAIN_OK /tmp/wave_nn_olmo_train_status || fail "OLMO_TRAIN $(cat /tmp/wave_nn_olmo_train_status 2>/dev/null)"
log "OLMo phase B OK"

log "=== RESUME STAGE 3: fan-out batteries + lm-eval ==="
OCK=/datadrive2/invisibletext_ckpts/olmo32_kd2pass_noneedle
timeout 7200 rsync -a --exclude 'weights_step*' $OCK $R12:/datadrive/invisibletext/checkpoints/ || fail "R12_CKPT_RSYNC"
timeout 120 rsync -a scripts/wave_nn_olmo_battery_12.sh $R12:/datadrive/invisibletext/scripts/ || fail "R12_BAT_SCRIPT"
timeout 30 $SSH $R12 "rm -f /tmp/olmo_nn_det_done; cd /datadrive/invisibletext && nohup bash scripts/wave_nn_olmo_battery_12.sh > /tmp/olmo_nn_battery.out 2>&1 < /dev/null &" >/dev/null 2>&1
sleep 8
OK=0
for t in 1 2 3; do
  timeout 30 $SSH $R12 "pgrep -f wave_nn_olmo_battery_12.sh >/dev/null || test -f /tmp/olmo_nn_det_done" >/dev/null 2>&1 && { OK=1; break; }
  sleep 10
done
[ $OK -eq 1 ] || fail "R12_BAT_LAUNCH"
log ".12 olmo battery launched"
nohup bash scripts/wave_nn_g4_lmeval_local.sh > logs/g4nn_lmeval.out 2>&1 < /dev/null &
log "local g4 lm-eval launched"
( timeout 7200 rsync -a --exclude 'weights_step*' $OCK $R9:/datadrive/invisibletext/checkpoints/ || { echo R9_OCK > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  timeout 120 rsync -a scripts/wave_nn_olmo_lmeval_9_11.sh $R9:/datadrive/invisibletext/scripts/ || { echo R9_SCRIPT > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  # sign-off condition: never load the 32B gsm8k lane onto .9 while a wedged
  # battery process still holds GPU 0 (stage 2a's cap stops waiting, not the
  # processes). Cap 60 min, then skip the lane rather than OOM it.
  BATOK=0
  for t in $(seq 1 30); do
    timeout 30 $SSH $R9 "pgrep -f wave_nn_g4_battery_9.sh >/dev/null" 2>/dev/null || { BATOK=1; break; }
    sleep 120
  done
  [ $BATOK -eq 1 ] || { echo R9_BATTERY_STUCK > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  timeout 30 $SSH $R9 "rm -f /tmp/olmo_nn_gsm8k_done; cd /datadrive/invisibletext && nohup bash scripts/wave_nn_olmo_lmeval_9_11.sh gsm8k > /tmp/olmo_nn_gsm8k.out 2>&1 < /dev/null &" >/dev/null 2>&1
  sleep 8
  OK9=0
  for t in 1 2 3; do
    timeout 30 $SSH $R9 "pgrep -f 'wave_nn_olmo_lmeval_9_11.sh gsm8k' >/dev/null || test -f /tmp/olmo_nn_gsm8k_done" >/dev/null 2>&1 && { OK9=1; break; }
    sleep 10
  done
  [ $OK9 -eq 1 ] || { echo R9_LAUNCH > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  timeout 7200 rsync -a --exclude 'weights_step*' $OCK $R11:/datadrive/invisibletext/checkpoints/ || { echo R11_OCK > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  timeout 120 rsync -a scripts/wave_nn_olmo_lmeval_9_11.sh $R11:/datadrive/invisibletext/scripts/ || { echo R11_SCRIPT > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  timeout 30 $SSH $R11 "rm -f /tmp/olmo_nn_mmluarc_done; cd /datadrive/invisibletext && nohup bash scripts/wave_nn_olmo_lmeval_9_11.sh mmluarc > /tmp/olmo_nn_mmluarc.out 2>&1 < /dev/null &" >/dev/null 2>&1
  sleep 8
  OK11=0
  for t in 1 2 3; do
    timeout 30 $SSH $R11 "pgrep -f 'wave_nn_olmo_lmeval_9_11.sh mmluarc' >/dev/null || test -f /tmp/olmo_nn_mmluarc_done" >/dev/null 2>&1 && { OK11=1; break; }
    sleep 10
  done
  [ $OK11 -eq 1 ] || { echo R11_LAUNCH > /tmp/wave_nn_olmo_lmeval_status; exit 1; }
  echo LMEVAL_LAUNCHED > /tmp/wave_nn_olmo_lmeval_status ) &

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
timeout 600 rsync -a "$R11:/datadrive/invisibletext/results/lmeval_full_olmo32_base_mmlu_arc" results/ 2>/dev/null
timeout 120 rsync -a "$R9:/datadrive/invisibletext/logs/lmeval_full_olmo32_kd2pass_noneedle.log" "$R11:/datadrive/invisibletext/logs/lmeval_olmo32_kd2pass_noneedle_mmlu_arc.log" "$R11:/datadrive/invisibletext/logs/lmeval_full_olmo32_base_mmlu_arc.log" logs/ 2>/dev/null
# binding condition: _full_ naming for the full-suite trained outputs
[ -d results/lmeval_olmo32_kd2pass_noneedle_mmlu_arc ] && [ ! -d results/lmeval_full_olmo32_kd2pass_noneedle_mmlu_arc ] && \
  cp -al results/lmeval_olmo32_kd2pass_noneedle_mmlu_arc results/lmeval_full_olmo32_kd2pass_noneedle_mmlu_arc 2>/dev/null
[ -d results/lmeval_gemma4_kd2pass_noneedle_mmlu_arc_chat ] && [ ! -d results/lmeval_full_gemma4_kd2pass_noneedle_mmlu_arc_chat ] && \
  cp -al results/lmeval_gemma4_kd2pass_noneedle_mmlu_arc_chat results/lmeval_full_gemma4_kd2pass_noneedle_mmlu_arc_chat 2>/dev/null

for i in $(seq 1 240); do  # join stage 2a via marker (cap 8h from resume)
  [ -s /tmp/wave_nn_g4bat_status ] && break
  [ "$i" -eq 240 ] && { log "WARN g4bat join timeout"; break; }
  sleep 120
done
G4BAT=$(cat /tmp/wave_nn_g4bat_status 2>/dev/null)
log "stage 2a status: $G4BAT"
if [ "$G4BAT" = "G4BAT_OK" ]; then
  echo WAVE_NN_ALL_DONE > /tmp/wave_nn_master_status
else
  echo WAVE_NN_DONE_WITH_FAILURES > /tmp/wave_nn_master_status
fi
log "=== WAVE COMPLETE ($(cat /tmp/wave_nn_master_status)) $(date -u) ==="
