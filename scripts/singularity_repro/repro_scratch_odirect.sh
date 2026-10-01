#!/bin/bash
# /scratch O_DIRECT repro for the Singularity platform team.
#
# /scratch IO health probe for ND96_H100_v5 draws (AOCTO-Singularity VC).
# RESOLVED 2026-10-01: "SIG-2" (DeepSpeed sync_pwrite ret=1) was a FALSE
# ALARM — deepspeed 0.19.x sync ops return the number of completed ops (1 on
# success, -1 on failure), not bytes; our gate asserted ret==numel(). The
# repro-r1 "failure" was a successful 4GB write at ~40 GB/s. See README.md.
# Still real and probed here:
#   SIG-1  dd oflag=direct to /scratch hangs in kernel D-state (0 bytes,
#          survives SIGKILL)             [r12 x2, r13; 3 pods 09-27..29;
#          not reproduced since]
#
# Runs in either mode:
#   * as a Singularity job (IT_OUT set by the yaml): logs persist to the
#     output mount; the DeepSpeed probe restores the cached venv from
#     $IT_OUT/envcache/itvenv_aio.tar (same output datastore the failing jobs
#     used) so it exercises the byte-exact production IO path.
#   * standalone on a node: `bash repro_scratch_odirect.sh [scratch_dir]`
#     (default /scratch). Logs go to ./repro_out. The DeepSpeed probe runs
#     only if `python3 -c "import deepspeed, torch"` already works; the
#     zero-dependency probes (sections 1-8) need nothing but coreutils+python3.
#
# Every potentially-hanging test is watchdogged from OUTSIDE the process
# (SIGTERM/SIGKILL cannot reach D-state; `wait` would block with it).
D() { echo "[repro $(date -u +%H:%M:%S)] $*"; }

if [ -n "${IT_OUT:-}" ]; then OUTD="$IT_OUT/preflight"; else OUTD="$(pwd)/repro_out"; fi
mkdir -p "$OUTD"
LOG="$OUTD/REPRO_$(date -u +%Y%m%dT%H%M%S).txt"
exec > >(tee -a "$LOG") 2>&1 || exec >> "$LOG" 2>&1
D "log: $LOG"
( sleep 3600; D "MASTER WATCHDOG: 60min cap, exiting with partial evidence"; kill -9 $$ ) &
WD=$!

SCRATCH_ROOT="${1:-/scratch}"
S="$SCRATCH_ROOT/reprowork"; mkdir -p "$S" || { D "FATAL: cannot mkdir $S"; exit 0; }

D "=== 1. context (node / user / mount / cgroup) ==="
hostname; uname -r; cat /proc/version 2>/dev/null
id; echo "user=$(whoami 2>/dev/null)"
grep -E "^(CapEff|CapBnd|Seccomp|NoNewPrivs)" /proc/self/status 2>/dev/null
findmnt -T "$S"; df -T "$S"
mount | grep -m4 -E "scratch|md0"
echo "aio-nr=$(cat /proc/sys/fs/aio-nr) aio-max-nr=$(cat /proc/sys/fs/aio-max-nr)"
D "cgroup:"
cat /proc/self/cgroup 2>/dev/null
cat /sys/fs/cgroup/io.max 2>/dev/null || echo "io.max unreadable"
head -4 /sys/fs/cgroup/io.stat 2>/dev/null || true
D "RAID state:"; cat /proc/mdstat 2>/dev/null || echo "mdstat unreadable"
lsblk -o NAME,SIZE,TYPE,ROTA,MODEL 2>/dev/null | head -14 || true

D "=== 2. buffered-IO control (4GB write + fdatasync; must pass everywhere) ==="
t0=$SECONDS
timeout 120 dd if=/dev/zero of=$S/buf.bin bs=16M count=256 conv=fdatasync 2>&1
D "buffered write rc=$? elapsed=$((SECONDS-t0))s"
t0=$SECONDS
timeout 60 dd if=$S/buf.bin of=/dev/null bs=16M 2>&1
D "buffered read rc=$? elapsed=$((SECONDS-t0))s"
rm -f $S/buf.bin

D "=== 3. python O_DIRECT errno probe (4MB aligned) ==="
timeout 60 python3 - $S <<'PYEOF'
import os, sys, mmap, errno, time
p = sys.argv[1] + "/pydirect.bin"
try:
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o644)
    print("open(O_DIRECT) OK")
    buf = mmap.mmap(-1, 4 << 20)
    buf.write(b"\xab" * (4 << 20))
    t0=time.time(); n = os.pwrite(fd, buf, 0); dt=time.time()-t0
    print(f"pwrite O_DIRECT: ret={n} bytes in {dt:.3f}s")
    os.close(fd)
except OSError as e:
    print(f"OSError errno={e.errno} ({errno.errorcode.get(e.errno)}): {e}")
PYEOF
D "python probe rc=$?"

D "=== 4. libaio io_setup/io_submit probe (raw SIG-2 path, no deepspeed) ==="
timeout 120 python3 - $S <<'PYEOF'
import ctypes, ctypes.util, os, sys, mmap
lib = ctypes.util.find_library("aio")
try:
    aio = ctypes.CDLL(lib or "libaio.so.1", use_errno=True)
except OSError as e:
    print(f"libaio unavailable ({e}) - skip"); sys.exit(0)
ctx = ctypes.c_ulong(0)
r = aio.io_setup(64, ctypes.byref(ctx))
print(f"io_setup(64) -> {r}" + ("" if r==0 else f" errno={ctypes.get_errno()}"))
if r == 0:
    class iocb(ctypes.Structure):
        _fields_=[("data",ctypes.c_void_p),("key",ctypes.c_uint),("aio_rw_flags",ctypes.c_int),
                  ("lio_opcode",ctypes.c_ushort),("reqprio",ctypes.c_short),("aio_fildes",ctypes.c_uint),
                  ("buf",ctypes.c_void_p),("nbytes",ctypes.c_ulong),("offset",ctypes.c_longlong),
                  ("res2",ctypes.c_longlong),("flags",ctypes.c_uint),("resfd",ctypes.c_uint)]
    fd = os.open(sys.argv[1]+"/aio.bin", os.O_WRONLY|os.O_CREAT|os.O_DIRECT, 0o644)
    m = mmap.mmap(-1, 1<<20)
    cb = iocb(); cb.lio_opcode=1; cb.aio_fildes=fd
    cb.buf = ctypes.addressof(ctypes.c_char.from_buffer(m)); cb.nbytes=1<<20; cb.offset=0
    pcb = ctypes.pointer(cb)
    r = aio.io_submit(ctx, 1, ctypes.byref(pcb))
    print(f"io_submit(1MB O_DIRECT write) -> {r}" + ("" if r>=0 else f" errno={ctypes.get_errno()}"))
    class io_event(ctypes.Structure):
        _fields_=[("data",ctypes.c_void_p),("obj",ctypes.c_void_p),("res",ctypes.c_longlong),("res2",ctypes.c_longlong)]
    class timespec(ctypes.Structure):
        _fields_=[("tv_sec",ctypes.c_long),("tv_nsec",ctypes.c_long)]
    ev = (io_event*1)(); ts = timespec(30,0)
    r = aio.io_getevents(ctx, 1, 1, ev, ctypes.byref(ts))
    print(f"io_getevents(30s) -> {r}; res={ev[0].res if r>0 else 'n/a'}  (healthy: res=1048576)")
PYEOF
D "libaio probe rc=$?"

# --- SIG-1: dd O_DIRECT, watchdogged with D-state capture -------------------
probe_dd() {  # label ddargs...
  local label=$1; shift
  D "=== $label ==="
  dd "$@" 2>&1 &
  local P=$!
  for i in $(seq 1 12); do
    sleep 10
    if ! kill -0 $P 2>/dev/null; then D "$label: dd exited within $((i*10))s"; wait $P; D "rc=$?"; return; fi
    ps -o pid,stat,wchan:32,etimes,cmd -p $P
    grep -H State /proc/$P/status 2>/dev/null
    cat /proc/$P/stack 2>/dev/null | head -6 || echo "(/proc/stack unreadable)"
  done
  D "$label: STILL ALIVE after 120s — sending TERM"
  kill -TERM $P 2>/dev/null; sleep 10
  if kill -0 $P 2>/dev/null; then
    D "$label: SURVIVED SIGTERM (uninterruptible). Final state:"
    ps -o pid,stat,wchan:32,etimes -p $P; grep -H State /proc/$P/status 2>/dev/null
    kill -KILL $P 2>/dev/null; sleep 5
    kill -0 $P 2>/dev/null && D "$label: SURVIVED SIGKILL = kernel D-state = SIG-1 REPRODUCED" || D "$label: died to SIGKILL only"
  else
    D "$label: died to SIGTERM (schedulable — throttle, not D-state)"
  fi
}
probe_dd "5. O_DIRECT write (1GB, no fsync) [SIG-1 path]" if=/dev/zero of=$S/dw.bin bs=16M count=64 oflag=direct
probe_dd "6. O_DIRECT+fsync write (1GB)" if=/dev/zero of=$S/dwf.bin bs=16M count=64 oflag=direct conv=fsync
[ -s $S/dw.bin ] && probe_dd "7. O_DIRECT read (of test-5 file)" if=$S/dw.bin of=/dev/null bs=16M iflag=direct

D "=== 8. dmesg tail (may be permission-blocked) ==="
dmesg 2>&1 | tail -6 || true

# --- SIG-2: EXACT production path — DeepSpeed AsyncIOBuilder sync_pwrite ----
# Byte-for-byte the preflight gate the failing training jobs ran (minus the
# bandwidth assert; here every ret value is reported instead of asserted).
D "=== 9. DeepSpeed aio probe (exact r10/r14 failure path) ==="
PY=python3
if [ -n "${IT_OUT:-}" ] && [ -f "$IT_OUT/envcache/itvenv_aio.tar" ] && [ ! -x /tmp/itvenv/bin/python3 ]; then
  D "restoring cached aio venv from output mount (cap 20min)..."
  timeout 1200 tar -xf "$IT_OUT/envcache/itvenv_aio.tar" -C /tmp && D "venv restore done" || D "venv restore failed/timed out"
fi
if [ -x /tmp/itvenv/bin/python3 ]; then
  PY=/tmp/itvenv/bin/python3
  export LD_LIBRARY_PATH="/tmp/itvenv/lib/aio:${LD_LIBRARY_PATH:-}"
  export LD_PRELOAD="/tmp/itvenv/lib/aio/libaio.so.1"
fi
if ! "$PY" -c "import torch, deepspeed" 2>/dev/null; then
  D "deepspeed/torch not importable with $PY — SKIPPING section 9 (sections 4-7 cover the kernel paths)"
else
  DSOK=/tmp/.repro_ds_done
  rm -f "$DSOK"
  (
    "$PY" - "$S" <<'PY_GATE'
import sys, time, torch
from deepspeed.ops.aio import AsyncIOBuilder
aio = AsyncIOBuilder().load()
h = aio.aio_handle(16 * 1024 * 1024, 16, False, True, 8)
path = sys.argv[1] + "/aio_bw.bin"
gb = 4
buf = torch.randint(0, 255, (gb << 30,), dtype=torch.uint8).pin_memory()
# deepspeed 0.19.x sync ops return the number of completed ops (1 on
# success), NOT bytes; -1 = failure. ret==numel() was the false-alarm bug.
t0 = time.time(); w = h.sync_pwrite(buf, path); tw = time.time() - t0
print(f"sync_pwrite ret={w} elapsed={tw:.2f}s write_gbps={gb/tw:.2f} (success: ret==1; failure: ret==-1)")
if w == -1:
    print("sync_pwrite returned -1  <== REAL aio failure"); sys.exit(0)
rd = torch.empty_like(buf).pin_memory()
t0 = time.time(); r = h.sync_pread(rd, path); tr = time.time() - t0
print(f"sync_pread ret={r} elapsed={tr:.2f}s read_gbps={gb/tr:.2f}")
if r == -1:
    print("sync_pread returned -1  <== REAL aio failure"); sys.exit(0)
print("roundtrip data match:", torch.equal(buf, rd))
PY_GATE
    rc=$?
    echo "deepspeed probe python rc=$rc"
    rm -f "$S/aio_bw.bin"
    [ $rc -eq 0 ] && touch "$DSOK"
  ) > /tmp/.repro_ds.log 2>&1 &
  DSPID=$!
  DSDONE=0
  for i in $(seq 1 60); do  # cap 15 min, poll only — never `wait` (D-state lesson)
    sleep 15
    if [ -f "$DSOK" ]; then DSDONE=1; break; fi
    kill -0 $DSPID 2>/dev/null || break
  done
  cat /tmp/.repro_ds.log || true
  if [ $DSDONE -ne 1 ]; then
    if kill -0 $DSPID 2>/dev/null; then
      D "deepspeed probe HUNG >15min. Process tree state (D-state check):"
      ps -o pid,stat,wchan:32,etimes,cmd --ppid $DSPID -p $DSPID 2>/dev/null
      kill -9 $DSPID 2>/dev/null
      D "deepspeed aio probe TIMED OUT <== matches r15-r22 aio_gate_timeout class"
    else
      D "deepspeed probe exited abnormally (log above)"
    fi
  fi
fi

# cleanup backgrounded: on a wedged fs rm itself can enter D-state and would
# otherwise suppress the terminal line below until the master watchdog fires
rm -rf "$S" 2>/dev/null &
kill $WD 2>/dev/null
D "REPRO COMPLETE — attach $LOG"
exit 0
