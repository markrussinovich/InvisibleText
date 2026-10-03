#!/bin/bash
# int4 lane launcher (coordinator unblock, 2026-10-01): claim-protocol wrapper
# + m3 pre-check (clean-load gate behavior under load_in_4bit, recorded).
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/int4_launch_status; rm -f $ST
G=""
for i in $(seq 1 720); do
  for C in 0 1 2 3; do
    U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $C)
    [ "$U" -lt 1024 ] && mkdir /tmp/.gpu_claim_$C 2>/dev/null && { G=$C; break 2; }
  done; sleep 60
done
[ -n "$G" ] || { echo INT4_NO_GPU > $ST; exit 1; }
trap "rmdir /tmp/.gpu_claim_$G 2>/dev/null" EXIT
echo "int4 lane claimed GPU $G $(date -u)"
# m3: record the clean-load gate's view of bnb loads (official ckpt + hub base)
for CK in checkpoints/v3b2_fullparam google/gemma-3-4b-it; do
  IT_LOAD_4BIT=1 CUDA_VISIBLE_DEVICES=$G venvs/g3/bin/python - "$CK" <<'PY' 2>&1 | grep -a M3 | tee -a logs/int4_m3_gate.log
import sys; sys.path.insert(0, "scripts")
from common import load_model
try:
    m = load_model(sys.argv[1])
    q = any("4bit" in type(x).__name__ for x in m.modules())
    print(f"M3 {sys.argv[1].split('/')[-1]} GATE_CLEAN quantized={q}")
except RuntimeError as e:
    print(f"M3 {sys.argv[1].split('/')[-1]} GATE_TRIP {str(e)[:80]}")
PY
done
grep -aq GATE_TRIP logs/int4_m3_gate.log && { echo INT4_M3_GATE_TRIP > $ST; exit 1; }
# canary-v2 preflight on the quantized official column
IT_LOAD_4BIT=1 CUDA_VISIBLE_DEVICES=$G venvs/g3/bin/python scripts/gen_canary.py \
  --ckpt checkpoints/v3b2_fullparam > logs/int4_canary.log 2>&1 \
  && echo "canary int4-column: PASS" || echo "canary int4-column: FAIL (reportable)"
GPU=$G bash scripts/filler_quant_9.sh
cp /tmp/filler_quant_status $ST 2>/dev/null || echo INT4_UNKNOWN > $ST
echo "INT4_LAUNCH_DONE $(cat $ST) $(date -u)"
