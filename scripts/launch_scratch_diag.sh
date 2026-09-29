#!/bin/bash
# /scratch direct-IO forensics (single process). Every test is watchdogged
# from OUTSIDE the potentially-D-state process; the whole script hard-caps
# at ~12 min and persists everything to the output mount synchronously.
D() { echo "[diag $(date -u +%H:%M:%S)] $*"; }
OUTD="$IT_OUT/preflight"; mkdir -p "$OUTD"
DIAG="$OUTD/DIAG_$(date -u +%Y%m%dT%H%M%S).txt"
exec > >(tee -a "$DIAG") 2>&1 || exec >> "$DIAG" 2>&1
( sleep 900; D "MASTER WATCHDOG: 15min cap, exiting 0 with partial evidence"; kill -9 $$ ) &
WD=$!

S=/scratch/diagwork; mkdir -p $S
D "=== 1. context ==="
findmnt -T $S; df -T $S
echo "aio-nr=$(cat /proc/sys/fs/aio-nr) aio-max-nr=$(cat /proc/sys/fs/aio-max-nr)"
D "cgroup io controllers:"
cat /sys/fs/cgroup/io.max 2>/dev/null || echo "io.max unreadable"
cat /sys/fs/cgroup/io.stat 2>/dev/null | head -4 || true
ls /sys/fs/cgroup/blkio 2>/dev/null | head -4 || true
uname -r; mount | grep -m2 scratch
D "RAID state:"; cat /proc/mdstat 2>/dev/null || echo "mdstat unreadable"
lsblk -o NAME,SIZE,TYPE,ROTA,MODEL 2>/dev/null | head -12 || true

D "=== 2. buffered-IO control (4GB write + fdatasync, 120s cap) ==="
t0=$SECONDS
timeout 120 dd if=/dev/zero of=$S/buf.bin bs=16M count=256 conv=fdatasync 2>&1
D "buffered write rc=$? elapsed=$((SECONDS-t0))s"
t0=$SECONDS
timeout 60 dd if=$S/buf.bin of=/dev/null bs=16M 2>&1
D "buffered read rc=$? elapsed=$((SECONDS-t0))s"
rm -f $S/buf.bin

D "=== 6. python O_DIRECT errno probe (4MB aligned) ==="
timeout 60 python3 - $S <<'PYEOF'
import os, sys, mmap, errno, time
p = sys.argv[1] + "/pydirect.bin"
try:
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o644)
    print("open(O_DIRECT) OK")
    buf = mmap.mmap(-1, 4 << 20)
    buf.write(b"\xab" * (4 << 20)); 
    t0=time.time(); n = os.pwrite(fd, buf, 0); dt=time.time()-t0
    print(f"pwrite O_DIRECT: ret={n} bytes in {dt:.3f}s")
    os.close(fd)
except OSError as e:
    print(f"OSError errno={e.errno} ({errno.errorcode.get(e.errno)}): {e}")
PYEOF
D "python probe rc=$?"

D "=== 7. libaio io_setup/io_submit probe ==="
timeout 60 python3 - $S <<'PYEOF'
import ctypes, ctypes.util, os, sys, mmap, time
lib = ctypes.util.find_library("aio")
aio = ctypes.CDLL(lib or "libaio.so.1", use_errno=True)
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
    print(f"io_getevents(30s) -> {r}; res={ev[0].res if r>0 else 'n/a'}")
PYEOF
D "libaio probe rc=$?"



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
    kill -0 $P 2>/dev/null && D "$label: SURVIVED SIGKILL = kernel D-state, definitive" || D "$label: died to SIGKILL only"
  else
    D "$label: died to SIGTERM (schedulable — throttle, not D-state)"
  fi
}
probe_dd "3. O_DIRECT write (1GB, no fsync)" if=/dev/zero of=$S/dw.bin bs=16M count=64 oflag=direct
probe_dd "4. O_DIRECT+fsync write (1GB)" if=/dev/zero of=$S/dwf.bin bs=16M count=64 oflag=direct conv=fsync
[ -s $S/dw.bin ] && probe_dd "5. O_DIRECT read (of test-3 file)" if=$S/dw.bin of=/dev/null bs=16M iflag=direct

D "=== 8. dmesg tail (may be blocked) ==="
dmesg 2>&1 | tail -6 || true
rm -rf $S
kill $WD 2>/dev/null
D "DIAG COMPLETE"
exit 0
