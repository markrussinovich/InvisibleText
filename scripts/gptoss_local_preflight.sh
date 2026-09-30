#!/bin/bash
# gpt-oss-120b LOCAL (.7) fullparam kd2pass — PREFLIGHT DECIDER. DRAFT, NOT
# SIGNED OFF, NOT LAUNCHED. CPU-only (no GPU use); ~30 min worst case.
#
# WHY THIS EXISTS — the two local variants and their budgets (2026-09-30):
#  V2 full host-RAM CPU offload (DeepSpeedCPUAdam): REJECTED ON SOURCE
#    EVIDENCE (DeepSpeed 0.19.7 stage3.py, verified in the shipped wheel
#    2026-09-30): the cpu-offload path is NOT tiled — it pre-allocates
#    persistent per-sub-group fp32 grad buffers at init
#    (_initialize_optimizer_states ~L1291-96, released only `if not
#    offload_optimizer`, _release_sub_group ~L2455) = 467G, PLUS the
#    full-partition grad-accum buffer on self.device=cpu
#    (_setup_for_real_optimizer L746-50, device L329) = 234G bf16, PLUS
#    master 467G + Adam m+v 934G -> 2,102G structural > 1,771G physical.
#    DEAD regardless of co-tenants. The ratio partial-offload knob
#    (offload_ratio/partial_offload, L187/254/1053-62) also misses:
#    GPU-side room ~356G < the ~386-470G the GPU share would need even
#    with co-tenants paused, before penalty-graph headroom. The only
#    stock TILED design is the nvme optimizer_swapper path = V1 below.
#  V1 ZeRO-Infinity NVMe offload to /mnt (this script's subject): optimizer
#    state 1.4T on /mnt (2.8T temp disk, 1.8T free; EPHEMERAL — lost on
#    dealloc, acceptable: states are per-attempt scratch like /scratch on
#    Singularity). Viability is BANDWIDTH: 2.8 TB IO per step (r9 measured);
#    r9 stepped 158 s at 20 GB/s. /mnt is sdd (SCSI-attached temp disk),
#    EXPECTED 1-2 GB/s => likely FAIL. This gate measures instead of
#    guessing: >=10 GB/s -> ~280 s/step -> 813 steps ~ 2.6-3 d = GO;
#    below -> NO-GO, local fullparam is off the table (report to user:
#    ticket-wait / relocate / recipe-level alternatives).
#
# Marker: /tmp/gptoss_local_preflight_status = GO bw=<w>/<r> | NO_GO <reason>
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/gptoss_local_preflight_status
rm -f "$ST"

# ---- venv (build-once; cp310 wheel with AIO+CPU_ADAM prebuilt on .11) ----
VENV=venvs/gptoss
if [ ! -x "$VENV/bin/python3" ]; then
  /usr/bin/python3.10 -m venv "$VENV" || { echo "NO_GO venv" > "$ST"; exit 1; }
  "$VENV/bin/pip" install --no-cache-dir --upgrade pip
  "$VENV/bin/pip" install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
  "$VENV/bin/pip" install --no-cache-dir transformers==5.14.1 tokenizers==0.22.1 \
    datasets==5.0.0 accelerate==1.15.0 safetensors==0.8.0 ninja
  "$VENV/bin/pip" install --no-cache-dir /tmp/gptoss_pkg/wheels/deepspeed-0.19.7-cp310-cp310-linux_x86_64.whl
  mkdir -p "$VENV/lib/aio" && cp /tmp/gptoss_pkg/code_r14/libaio/libaio.so* "$VENV/lib/aio/"
fi
PY=$VENV/bin/python3
export LD_PRELOAD="$PWD/$VENV/lib/aio/libaio.so.1"

# ---- capacity: /mnt needs states 1.4T + bf16 weights 234G + headroom ----
AVAIL=$(df -BG --output=avail /mnt | tail -1 | tr -dc 0-9)
[ "$AVAIL" -ge 1750 ] || { echo "NO_GO capacity /mnt=${AVAIL}G (<1750)" > "$ST"; exit 1; }

# ---- co-tenant snapshot + RAM headroom (buffers/pins only ~100-150G) ----
ps -eo pid,rss,comm --sort=-rss | head -15
AVAIL_RAM=$(free -g | awk '/^Mem:/{print $7}')
[ "$AVAIL_RAM" -ge 400 ] || { echo "NO_GO ram avail=${AVAIL_RAM}G (<400)" > "$ST"; exit 1; }

# ---- pinned-alloc probe: Infinity staging buffers (clean abort, no OOM) ----
"$PY" - <<'EOF' || { echo "NO_GO pinned-probe" > "$ST"; exit 1; }
import torch
bufs = [torch.empty(10 << 30, dtype=torch.uint8).pin_memory() for _ in range(10)]
print("pinned 100G ok"); del bufs
EOF

# ---- THE gate: watchdogged DeepSpeed-aio bandwidth probe on /mnt ----
# (exact r14 pattern: backgrounded, poll-only, never `wait` on a possibly
#  D-state child; probe uses the training IO path, not dd)
NVME_DIR=/mnt/ds_nvme; mkdir -p "$NVME_DIR"
GATE_OK=/tmp/.gptoss_local_gate_ok; rm -f "$GATE_OK"
( "$PY" - "$NVME_DIR" <<'EOF'
import sys, time, torch
from deepspeed.ops.aio import AsyncIOBuilder
aio = AsyncIOBuilder().load()
h = aio.aio_handle(16*1024*1024, 16, False, True, 8)
path = sys.argv[1] + "/aio_bw.bin"; gb = 4
buf = torch.randint(0, 255, (gb << 30,), dtype=torch.uint8).pin_memory()
t0=time.time(); w=h.sync_pwrite(buf, path); tw=time.time()-t0
assert w == buf.numel(), f"aio write ret={w}"
rd = torch.empty_like(buf).pin_memory()
t0=time.time(); r=h.sync_pread(rd, path); tr=time.time()-t0
assert r == buf.numel() and torch.equal(buf, rd)
print(f"AIO_BW write={gb/tw:.2f} read={gb/tr:.2f} GB/s")
assert min(gb/tw, gb/tr) >= 10, "below 10 GB/s viability floor"
EOF
  rc=$?; rm -f "$NVME_DIR/aio_bw.bin"; [ $rc -eq 0 ] && touch "$GATE_OK"
) > /tmp/.gptoss_local_gate.log 2>&1 &
GP=$!
for i in $(seq 1 100); do sleep 15; [ -f "$GATE_OK" ] && break; kill -0 $GP 2>/dev/null || break; done
cat /tmp/.gptoss_local_gate.log
if [ -f "$GATE_OK" ]; then
  BW=$(grep -o 'write=[0-9.]* read=[0-9.]*' /tmp/.gptoss_local_gate.log)
  echo "GO $BW" > "$ST"
else
  kill -9 $GP 2>/dev/null; echo "NO_GO aio_gate (see /tmp/.gptoss_local_gate.log)" > "$ST"; exit 1
fi
echo "PREFLIGHT $(cat $ST)"
