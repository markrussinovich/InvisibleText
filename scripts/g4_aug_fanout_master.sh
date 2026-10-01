#!/bin/bash
# gemma-4 AUG post-train fanout orchestrator (USER 10-01: .11/.12 authorized
# for g4 batteries in parallel). Runs LOCAL on .7, nohup.
#   gate:   local train exit + final ckpt index + 2 shards in OUT
#   dist:   rsync ckpt .7 -> .9, then RELAY .9 -> .11 and .9 -> .12 (parallel;
#           offloads .7 uplink); verify index + shard count at each hop
#   launch: .9  = scripts/g4_aug_battery_9.sh   (detection battery, 4 lanes)
#           .11 = scripts/g4_aug_lmeval_11.sh   (MMLU/ARC full-suite chat)
#           .12 = scripts/g4_aug_lmeval_12.sh   (GSM8K full-suite)
#           ship discipline: scp ONLY the lane script + md5 gate; one ssh per
#           launch; 3-probe liveness verify
#   after:  poll status markers; pull battery outputs from .9; run local
#           judge (scripts/g4_aug_judge_local.sh); pull lmeval results
# Status: /tmp/g4_aug_fanout_status   Log: logs/g4_aug_fanout.log
set -uo pipefail
cd /datadrive/invisibletext
OUT=/mnt/invisibletext_scratch/gemma4_kd2pass_aug
ST=/tmp/g4_aug_fanout_status
L=logs/g4_aug_fanout.log
exec >> "$L" 2>&1
echo "=== fanout master start $(date -u) ==="
rm -f $ST

# ---- gate: wait for training to finish (process exit) + final ckpt ----
for i in $(seq 1 240); do   # cap 4h of waiting
  if ! kill -0 3089634 2>/dev/null; then break; fi
  sleep 60
done
kill -0 3089634 2>/dev/null && { echo "TRAIN_STILL_RUNNING after 4h cap" > $ST; exit 1; }
sleep 30
if [ ! -f "$OUT/model.safetensors.index.json" ]; then
  echo "G4AUG_FANOUT_NO_FINAL_CKPT (train exited without final save — check logs/gemma4_train_kd2pass_aug.log)" > $ST
  exit 1
fi
NSH=$(ls "$OUT"/model-0000*.safetensors 2>/dev/null | wc -l)
echo "train done; final ckpt: index + $NSH shards at $(date -u)"
[ "$NSH" -ge 2 ] || { echo "G4AUG_FANOUT_SHARDS=$NSH (<2)" > $ST; exit 1; }
tail -5 logs/gemma4_train_kd2pass_aug.log | grep -a "step\|loss" | tail -2

# ---- distribute: .7 -> .9, then .9 -> {.11,.12} relay ----
echo "rsync ckpt -> .9 start $(date -u)"
rsync -a --delete --exclude "weights_step*" "$OUT"/ 10.2.0.9:/datadrive/invisibletext/checkpoints/gemma4_kd2pass_aug/ \
  || { echo G4AUG_FANOUT_RSYNC9_FAIL > $ST; exit 1; }
ssh 10.2.0.9 '[ -f /datadrive/invisibletext/checkpoints/gemma4_kd2pass_aug/model.safetensors.index.json ] && [ $(ls /datadrive/invisibletext/checkpoints/gemma4_kd2pass_aug/model-0000*.safetensors | wc -l) -ge 2 ]' \
  || { echo G4AUG_FANOUT_VERIFY9_FAIL > $ST; exit 1; }
echo "relay .9 -> .11/.12 start $(date -u)"
ssh 10.2.0.9 '
  rsync -a --delete --exclude "weights_step*" /datadrive/invisibletext/checkpoints/gemma4_kd2pass_aug/ 10.2.0.11:/datadrive/invisibletext/checkpoints/gemma4_kd2pass_aug/ & P1=$!
  rsync -a --delete --exclude "weights_step*" /datadrive/invisibletext/checkpoints/gemma4_kd2pass_aug/ 10.2.0.12:/datadrive/invisibletext/checkpoints/gemma4_kd2pass_aug/ & P2=$!
  wait $P1 || exit 1; wait $P2 || exit 2' \
  || { echo G4AUG_FANOUT_RELAY_FAIL > $ST; exit 1; }
for T in 11 12; do
  ssh 10.2.0.$T '[ -f /datadrive/invisibletext/checkpoints/gemma4_kd2pass_aug/model.safetensors.index.json ] && [ $(ls /datadrive/invisibletext/checkpoints/gemma4_kd2pass_aug/model-0000*.safetensors | wc -l) -ge 2 ]' \
    || { echo G4AUG_FANOUT_VERIFY${T}_FAIL > $ST; exit 1; }
done
echo "ckpt on all three boxes $(date -u)"

# ---- staging gate: positive per-box checks (C2b; hub not required - C5) ----
stage_ok() { # host dataset-pattern
  ssh 10.2.0.$1 "test -x /datadrive/invisibletext/venvs/g3/bin/lm_eval && ls ~/.cache/huggingface/datasets 2>/dev/null | grep -qi $2"
}
S11=0; S12=0
for i in $(seq 1 90); do
  [ "$S11" = "1" ] || { stage_ok 11 mmlu && S11=1; }
  [ "$S12" = "1" ] || { stage_ok 12 gsm8k && S12=1; }
  [ "$S11" = "1" ] && [ "$S12" = "1" ] && break
  sleep 60
done
[ "$S11" = "1" ] && [ "$S12" = "1" ] || { echo "G4AUG_FANOUT_STAGING_INCOMPLETE s11=$S11 s12=$S12" > $ST; exit 1; }
echo "staging verified on .11/.12"

# ---- launch lanes (scp only the lane script, md5 gate, 1 ssh + 3-probe) ----
launch() { # host script marker
  local H=$1 S=$2 M=$3
  local MD5=$(md5sum "scripts/$S" | cut -d" " -f1)
  scp -q "scripts/$S" 10.2.0.$H:/datadrive/invisibletext/scripts/"$S" || { echo "SCP_FAIL_$H"; return 1; }
  ssh 10.2.0.$H "cd /datadrive/invisibletext && [ \$(md5sum scripts/$S | cut -d' ' -f1) = $MD5 ] && rm -f $M && mkdir -p logs" \
    || { echo "MD5_GATE_FAIL_$H"; return 1; }
  # proven fleet pattern (wave_nn_master): whole remote command is the nohup;
  # launch-ssh rc untrustworthy, the 3-probe loop below is the real verifier
  ssh 10.2.0.$H "cd /datadrive/invisibletext && nohup bash scripts/$S > logs/${S%.sh}_run.log 2>&1 < /dev/null &"
  for p in 1 2 3; do
    sleep 20
    ssh 10.2.0.$H "pgrep -f scripts/$S >/dev/null && echo probe${p}_alive_$H || cat $M 2>/dev/null" | tail -1
  done
}
launch 9  g4_aug_battery_9.sh  /tmp/g4_aug_bat_status
launch 11 g4_aug_lmeval_11.sh  /tmp/g4_aug_lm11_status
launch 12 g4_aug_lmeval_12.sh  /tmp/g4_aug_lm12_status
echo "all lanes launched $(date -u)"

# ---- poll completion ----
BAT=""; LM11=""; LM12=""
for i in $(seq 1 1440); do   # cap 24h (C4: full MMLU+ARC chat 31B/A100 can exceed 12h)
  [ -z "$BAT" ]  && BAT=$(ssh  10.2.0.9  'cat /tmp/g4_aug_bat_status  2>/dev/null' || true)
  [ -z "$LM11" ] && LM11=$(ssh 10.2.0.11 'cat /tmp/g4_aug_lm11_status 2>/dev/null' || true)
  [ -z "$LM12" ] && LM12=$(ssh 10.2.0.12 'cat /tmp/g4_aug_lm12_status 2>/dev/null' || true)
  echo "[poll $i $(date -u +%H:%M)] bat='$BAT' lm11='$LM11' lm12='$LM12'"
  [ -n "$BAT" ] && [ -n "$LM11" ] && [ -n "$LM12" ] && break
  sleep 60
done

# ---- pull results ----
rsync -a '10.2.0.9:/datadrive/invisibletext/results/*gemma4_kd2pass_aug*' results/ 2>/dev/null || true
rsync -a '10.2.0.9:/datadrive/invisibletext/logs/*gemma4*aug*' logs/pulled_9/ 2>/dev/null || true
rsync -a '10.2.0.11:/datadrive/invisibletext/results/lmeval_full_gemma4_kd2pass_aug_mmlu_arc_chat' results/ 2>/dev/null || true
rsync -a '10.2.0.12:/datadrive/invisibletext/results/lmeval_full_gemma4_kd2pass_aug_gsm8k' results/ 2>/dev/null || true

# ---- local judge (needs battery gen outputs pulled above) ----
JUDGE="SKIPPED"
if [ "$BAT" = "G4_AUG_BAT_OK" ]; then
  export G4J_GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
  bash scripts/g4_aug_judge_local.sh > logs/g4_aug_judge_run.log 2>&1 && JUDGE="OK" || JUDGE="FAIL"
fi

echo "G4AUG_FANOUT_DONE bat=$BAT lm11=$LM11 lm12=$LM12 judge=$JUDGE" | tee $ST
