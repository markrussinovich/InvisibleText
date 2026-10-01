#!/bin/bash
# LENGTHGEN master — build once, then 4 budget shards in PARALLEL on GPUs
# 0-3 (parallelization directive 10-01; scheduling-only change to the
# approved lane). Collector writes LG_OK only when all four shard markers
# are OK. Status: /tmp/lengthgen_status
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/lengthgen_status; rm -f $ST /tmp/lg_b320_status /tmp/lg_b640_status /tmp/lg_b1280_status /tmp/lg_b2560_status
PY=venvs/g3/bin/python
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME=/datadrive/huggingface   # bashrc not sourced under non-interactive ssh/nohup
[ -d checkpoints/v3b2_fullparam ] || { echo LG_NO_CKPT > $ST; exit 1; }
$PY -c "import transformers,torch;assert transformers.__version__.startswith('5.17');assert torch.cuda.is_available()" \
  || { echo LG_ENV_FAIL > $ST; exit 1; }

$PY - > logs/gemma3_lg_build.log 2>&1 <<'PYEOF' || { echo LG_BUILD_FAIL > /tmp/lengthgen_status; exit 1; }
import sys
sys.path.insert(0, "scripts")
from data_niah import build_length_series, build_canary_length_series
BUDGETS = [320, 640, 1280, 2560]
build_length_series(BUDGETS, out_prefix="data/niah_lg", n_paired=180)
build_canary_length_series(BUDGETS, out_prefix="data/probe_lg", n_per_budget=2000)
PYEOF

GPU=0
for B in 320 640 1280 2560; do
  BUDGET=$B GPU=$GPU nohup bash scripts/lengthgen_shard_12.sh \
    > logs/lengthgen_shard_${B}.log 2>&1 < /dev/null &
  GPU=$((GPU+1))
done
wait
S=""; OK=1
for B in 320 640 1280 2560; do
  M=$(cat /tmp/lg_b${B}_status 2>/dev/null)
  S="$S b${B}=${M:-MISSING}"
  [ "$M" = "LG_B${B}_OK" ] || OK=0
done
[ $OK -eq 1 ] && echo LG_OK > $ST || echo "LG_FAIL$S" > $ST
echo "LG_DONE $(cat $ST)$S $(date -u)"
