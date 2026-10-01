#!/bin/bash
# DECOY experiment master chain — runs ON 10.2.0.9 (nohup).
# profile -> train -> battery, gated on each stage's status marker.
# Status: /tmp/decoy_master_status
set -uo pipefail
cd /datadrive/invisibletext
MS=/tmp/decoy_master_status; rm -f $MS
echo "decoy master start $(date -u)"
# gates: env + inputs present
venvs/g3/bin/python -c "import transformers,torch;assert transformers.__version__.startswith('5.17');assert torch.cuda.is_available()" \
  || { echo DECOY_MASTER_ENV_FAIL > $MS; exit 1; }
for f in data/train_general.jsonl data/probe_general.jsonl data/niah_instances.jsonl data/eval_general.jsonl; do
  [ -s $f ] || { echo "DECOY_MASTER_MISSING $f" > $MS; exit 1; }
done
if [ "$(cat /tmp/decoy_profile_status 2>/dev/null)" = "DECOY_PROF_OK" ] \
   && [ -s data/decoy_base_profile_gemma3.json ]; then
  echo "profile already OK - skipping (idempotent relaunch)"
else
  bash scripts/decoy_profile_9.sh
fi
[ "$(cat /tmp/decoy_profile_status 2>/dev/null)" = "DECOY_PROF_OK" ] \
  || { echo "DECOY_MASTER_STOP profile: $(cat /tmp/decoy_profile_status 2>/dev/null)" > $MS; exit 1; }
bash scripts/decoy_train_9.sh
[ "$(cat /tmp/decoy_train_status 2>/dev/null)" = "DECOY_TRAIN_OK" ] \
  || { echo "DECOY_MASTER_STOP train: $(cat /tmp/decoy_train_status 2>/dev/null)" > $MS; exit 1; }
bash scripts/decoy_battery_9.sh
echo "DECOY_MASTER_DONE profile=OK train=OK battery=$(cat /tmp/decoy_bat_status 2>/dev/null) $(date -u)" | tee $MS
