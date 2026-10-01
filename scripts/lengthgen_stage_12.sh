#!/bin/bash
# LENGTHGEN staging (R5) — runs LOCAL on .7, ships everything .12 needs with
# an md5 gate. B1 isolation: common.py shipped is the GIT-HEAD copy (not the
# working tree's NATTRIG trigger-patched one; defaults are byte-identical,
# but .12 must never carry the trigger env machinery). DO NOT LAUNCH the
# experiment (third review pending).
set -uo pipefail
cd /datadrive/invisibletext
STAGE=/tmp/lg_stage; rm -rf $STAGE; mkdir -p $STAGE/scripts $STAGE/data
git show HEAD:scripts/common.py > $STAGE/scripts/common.py
for f in data_niah.py probe.py detect_attention.py eval_niah.py \
         eval_general.py data_general.py erasure.py lengthgen_eval_12.sh; do
  cp scripts/$f $STAGE/scripts/
done
cp data/gemma4_eval_general.jsonl data/holdout_exclude.json $STAGE/data/
( cd $STAGE && find . -type f -exec md5sum {} \; > /tmp/lg_ship.md5 )
rsync -a $STAGE/scripts/ 10.2.0.12:/datadrive/invisibletext/scripts/
rsync -a $STAGE/data/ 10.2.0.12:/datadrive/invisibletext/data/
scp -q /tmp/lg_ship.md5 10.2.0.12:/tmp/
ssh 10.2.0.12 'cd /datadrive/invisibletext && md5sum -c /tmp/lg_ship.md5 --quiet && echo LG_SHIP_MD5_OK'
# the ~8G official checkpoint
rsync -a checkpoints/v3b2_fullparam 10.2.0.12:/datadrive/invisibletext/checkpoints/
ssh 10.2.0.12 'ls /datadrive/invisibletext/checkpoints/v3b2_fullparam/model*.safetensors >/dev/null && echo LG_CKPT_OK; grep HF_HOME ~/.bashrc'
# base model: .12 has connectivity (verified 10-01) and HF_HUB_OFFLINE is
# dropped in the eval script, so google/gemma-3-4b-it resolves via the hub
# on first use into .12's HF_HOME; pre-pull it here to front-load the cost:
ssh 10.2.0.12 'cd /datadrive/invisibletext && venvs/g3/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download(\"google/gemma-3-4b-it\")" && echo LG_MODEL_PULL_OK'
echo "LG_STAGED $(date -u) — do NOT launch; third review pending"
