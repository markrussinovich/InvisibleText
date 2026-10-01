#!/bin/bash
# r24: r23 minus one landmine - the tripwire-count line used bc, absent from
# the image; r23's Stage A itself was PERFECT (8/8 shards, tripwires 14.0-20.0
# in band [8,60], chunk-verify PASS, no Xid on H100) but the empty count
# failed the gate before the cache persisted. One-line fix, no other change.
# r23: r14 + CORRECTED deepspeed-0.19.x return-semantics asserts. sync_pwrite/
# sync_pread return the completed-op count (1 on success, -1 on failure), NOT
# bytes; the old ==numel() asserts caused the r10/r14-r22 false 'aio failed'
# aborts (r9 hit the same assert non-fatally and trained 34h fine; repro-r1
# measured the 'failing' 4GB write at ~40 GB/s). No platform fix needed.
# r14 was: dd probe replaced by watchdogged aio-path gate (r12/r13 D-state livelock).
# r23 ALSO moves to the AUG mix (user 09-30 04:5x: aug is the official maximized
# recipe, all scale-axis families): data/gptoss_train_aug.jsonl, 45,999 rows =
# 26k nogen+niah VERBATIM BYTE PREFIX + 19,999 v2 task rows (manifest-verified,
# holdout scan PASSED logs/gptoss_aug_holdout.log). Stage A recomputed in-job
# (strided shards; the local 26k cache keys don't map). --logit-chunk 128 is
# MANDATORY for this family (Xid 31 long-row full-vocab logits, 05:5x sign-off);
# --logit-chunk-verify runs first (in-job tf differs from the tf4.57.1 the head
# math was verified on - bitwise anchor + chunk==legacy assert must pass here).
# gpt-oss-120b kd2pass — r12: r11 + preflight output persisted to the output mount (r11 clean-aborted in 2m54s with the reason stranded in unreadable std_log) (r10 died on its node with sync_pwrite failure; dd O_DIRECT gate had passed).
#   Stage A: vetoed-teacher logit precompute (dense-MoE veto, hybrid top-64 +
#            32 sampled-tail cache), 8 shards on 2x 4-GPU replicas, cache
#            persisted to the output mount so interruptions never redo it.
#   Stage B: train_kd_cached.py under ZeRO-Infinity NVMe offload (r9 recipe:
#            optimizer state per-attempt ephemeral on /scratch, resume
#            weights-only, preflight gates before anything expensive).
# NO silent KL-only fallback: if the penalty graph OOMs it fails at step 1
# (cheap — auto-resume from step 0) and the sign-off rules on KL-only.
set -euo pipefail
echo "boot rank=${RANK:-?} local_rank=${LOCAL_RANK:-?} host=$(hostname) wd=$(pwd)"

export HF_HOME=/tmp/hf_home
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME"

VENV=/tmp/itvenv
PY=$VENV/bin/python3
export LD_LIBRARY_PATH="$VENV/lib/aio:${LD_LIBRARY_PATH:-}"
VENV_TAR="$IT_OUT/envcache/itvenv_aio.tar"
NVME_DIR="$(pwd)/ds_nvme"
TCACHE="$NVME_DIR/tcache"                 # job-local numpy cache (~7 GB)
TCACHE_MOUNT="$IT_OUT/tcache_aug"         # persisted copy (survives attempts; _aug: never collides with any 26k-keyed cache)
TRAIN_FILE="data/gptoss_train_aug.jsonl"   # ships in the code snapshot (aug union)
DEPS_DONE=/tmp/.gptoss_deps_done
DEPS_FAIL=/tmp/.gptoss_deps_fail
ABORT_FLAG=/tmp/.gptoss_preflight_abort
STAGEA_DONE=/tmp/.gptoss_stagea_done
STAGEA_FAIL=/tmp/.gptoss_stagea_fail

if [ "${LOCAL_RANK:-0}" = "0" ]; then
  (
    set -e
    mkdir -p "$IT_OUT/preflight"
    PFLOG="$IT_OUT/preflight/rank0_$(date -u +%Y%m%dT%H%M%S).log"
    echo "pflog probe $(date -u)" >> "$PFLOG" 2>/dev/null || PFLOG=/dev/null
    exec > >(tee -a "$PFLOG") 2>&1
    echo "preflight log persisted to output mount: $PFLOG"
    # abort reason must survive container teardown: synchronous own-file write
    # (open-write-close forces the blobfuse upload) before the exit-0 abort.
    abort() {
      echo "PREFLIGHT_ABORT $*"
      printf '%s\n' "PREFLIGHT_ABORT $*" > "$IT_OUT/preflight/ABORT_$(date -u +%s).txt" || true
      touch "$ABORT_FLAG"
      exit 0
    }
    # ---- venv (aio-enabled deepspeed wheel shipped in code snapshot) ----
    if [ -f "$VENV_TAR" ]; then
      echo "restoring cached aio venv from mount..."
      timeout 1800 tar -xf "$VENV_TAR" -C /tmp || abort "reason=venv_restore_timeout_or_fail"
      echo "venv restore done $(date -u)"
    else
      python3 -m venv "$VENV"
      "$PY" -m pip install --no-cache-dir --upgrade pip
      "$PY" -m pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
      "$PY" -m pip install --no-cache-dir transformers==5.14.1 tokenizers==0.22.1 datasets==5.0.0 \
          accelerate==1.15.0 safetensors==0.8.0 ninja
      "$PY" -m pip install --no-cache-dir wheels/deepspeed-*.whl
      mkdir -p "$VENV/lib/aio" && cp libaio/libaio.so* "$VENV/lib/aio/"
      mkdir -p "$IT_OUT/envcache"
      tar -cf /tmp/itvenv_aio.tar -C /tmp itvenv && mv /tmp/itvenv_aio.tar "$VENV_TAR"
      echo "aio venv built and cached to mount"
    fi
    export LD_PRELOAD="$VENV/lib/aio/libaio.so.1"

    # ---- sanity: training data shipped in snapshot, expected row count ----
    nrows=$(wc -l < "$TRAIN_FILE")
    echo "PREFLIGHT train_rows=$nrows"
    if [ "$nrows" != "45999" ]; then
      abort "reason=data rows=$nrows (!=45999 aug union)"
    fi

    # ---- PREFLIGHT GATE (fails fast, before the model load) ----
    mkdir -p "$NVME_DIR"
    { findmnt -T "$NVME_DIR"; df -T "$NVME_DIR"; } || true
    avail_gb=$(df -BG --output=avail "$NVME_DIR" | tail -1 | tr -dc 0-9)
    echo "PREFLIGHT scratch_avail_gb=$avail_gb"
    if [ "$avail_gb" -lt 2000 ]; then
      abort "reason=capacity avail_gb=$avail_gb (<2000: 1.4TB optimizer + cache + headroom)"
    fi
    # ---- disk gate: aio-path probe in a WATCHDOGGED SUBSHELL (r14) ----
    # r12/r13 lesson: dd O_DIRECT can hang in D-state; in-line `timeout`
    # never fires (SIGTERM cannot reach D-state) and `wait` blocks with it.
    # So: the gate runs backgrounded; the main script polls with sleep and
    # NEVER waits on the gate's children. Probe uses the EXACT IO path
    # training uses (DeepSpeed aio sync_pwrite/pread), not dd.
    GATE_OK_F=/tmp/.gptoss_diskgate_ok
    rm -f "$GATE_OK_F"
    (
      "$PY" - "$NVME_DIR" <<'PY_GATE'
import sys, time, torch
from deepspeed.ops.aio import AsyncIOBuilder
aio = AsyncIOBuilder().load()
h = aio.aio_handle(16 * 1024 * 1024, 16, False, True, 8)
path = sys.argv[1] + "/aio_bw.bin"
gb = 4
buf = torch.randint(0, 255, (gb << 30,), dtype=torch.uint8).pin_memory()
t0 = time.time(); w = h.sync_pwrite(buf, path); tw = time.time() - t0
# deepspeed 0.19.x: sync ops return completed-op count (1), not bytes; -1 = failure
assert w != -1, f"aio write failed ret={w}"
rd = torch.empty_like(buf).pin_memory()
t0 = time.time(); r = h.sync_pread(rd, path); tr = time.time() - t0
assert r != -1, f"aio read failed ret={r}"
assert torch.equal(buf, rd), "aio roundtrip mismatch"
print(f"PREFLIGHT aio_write_gbps={gb/tw:.2f} aio_read_gbps={gb/tr:.2f}")
assert min(gb/tw, gb/tr) >= 10, f"aio bandwidth too low for viable steps: w={gb/tw:.2f} r={gb/tr:.2f} (need >=10 GB/s; r9 healthy nodes 20-48)"
print("PREFLIGHT aio gate OK")
PY_GATE
      rc=$?
      rm -f "$NVME_DIR/aio_bw.bin"
      [ $rc -eq 0 ] && touch "$GATE_OK_F"
    ) > /tmp/.gptoss_diskgate.log 2>&1 &
    GATEPID=$!
    GATE_DONE=0
    for i in $(seq 1 100); do  # cap 25 min, poll only — never `wait`
      sleep 15
      if [ -f "$GATE_OK_F" ]; then GATE_DONE=1; break; fi
      kill -0 $GATEPID 2>/dev/null || break  # gate exited without OK = fail
    done
    cat /tmp/.gptoss_diskgate.log || true
    if [ $GATE_DONE -ne 1 ]; then
      kill -9 $GATEPID 2>/dev/null || true
      abort "reason=aio_gate_timeout_or_fail (25min cap; r12/r13 D-state class — if this recurs, NVMe offload is broken platform-wide)"
    fi
    echo "PREFLIGHT fs/mount diagnostics for $NVME_DIR:"
    findmnt -T "$NVME_DIR" || true
    df -T "$NVME_DIR" || true
    echo "PREFLIGHT kernel aio contexts: aio-nr=$(cat /proc/sys/fs/aio-nr) aio-max-nr=$(cat /proc/sys/fs/aio-max-nr)"
    rc=0
    timeout 900 "$PY" - "$NVME_DIR" <<'PY_EOF' || rc=$?
import sys, torch
from deepspeed.ops.aio import AsyncIOBuilder
aio = AsyncIOBuilder().load()
h = aio.aio_handle(16 * 1024 * 1024, 16, False, True, 2)
buf = torch.randint(0, 255, (1 << 30,), dtype=torch.uint8).pin_memory()
path = sys.argv[1] + "/aio_smoke.bin"
w = h.sync_pwrite(buf, path)
if w == -1:  # 0.19.x: -1 = failure, 1 = success (op count, not bytes)
    aio = open("/proc/sys/fs/aio-nr").read().strip()
    raise AssertionError(f"aio write failed ret={w} aio-nr={aio}")
rd = torch.empty_like(buf).pin_memory()
r = h.sync_pread(rd, path)
assert r != -1, f"aio read failed ret={r}"
assert torch.equal(buf, rd), "aio roundtrip mismatch"
print("PREFLIGHT aio smoke OK (1GB roundtrip verified)")
PY_EOF
    [ $rc -eq 124 ] && abort "reason=aio_smoke_timeout_900s"
    [ $rc -ne 0 ] && exit $rc
    rm -f "$NVME_DIR/aio_smoke.bin"

    # ---- Stage A: teacher cache (restore from mount, else compute) ----
    mkdir -p "$TCACHE"
    if [ -f "$TCACHE_MOUNT/tcache.done" ]; then
      echo "Stage A: restoring persisted teacher cache from mount"
      timeout 1800 cp "$TCACHE_MOUNT"/shard_*.npz "$TCACHE/" || abort "reason=tcache_restore_timeout_or_fail"
      n=$(ls "$TCACHE"/shard_*.npz | wc -l)
      [ "$n" = "8" ] || { echo "Stage A restore incomplete ($n/8)"; exit 1; }
    else
      echo "Stage A: precomputing vetoed-teacher logits (2 replicas x 4 GPUs, 4 shards each)"
      run_replica() { # $1=gpus  $2..=shard ids
        local gpus=$1; shift
        echo "Stage A: logit-chunk head-math verify on GPUs $gpus"
        CUDA_VISIBLE_DEVICES=$gpus IT_MODEL="$IT_MODEL_MOUNT" IT_TAG=gptoss_ \
          IT_DEVICE_MAP=auto \
          "$PY" scripts/precompute_teacher_logits.py \
            --logit-chunk 128 --logit-chunk-verify \
            > "stagea_verify_$1.log" 2>&1 || { echo "chunk verify FAILED on $gpus"; cat "stagea_verify_$1.log"; return 1; }
        grep -h "logit-chunk verify gpt_oss: PASS" "stagea_verify_$1.log"
        for s in "$@"; do
          echo "Stage A: shard $s on GPUs $gpus"
          CUDA_VISIBLE_DEVICES=$gpus IT_MODEL="$IT_MODEL_MOUNT" IT_TAG=gptoss_ \
            IT_TRIPWIRE_POST_MIN=8 IT_TRIPWIRE_POST_MAX=60 \
            IT_DEVICE_MAP=auto \
            "$PY" scripts/precompute_teacher_logits.py \
              --train-file "$TRAIN_FILE" --shard "$s" --num-shards 8 \
              --bs 4 --tail-samples 32 --logit-chunk 128 --out-dir "$TCACHE" \
              > "stagea_shard$s.log" 2>&1
        done
      }
      run_replica 0,1,2,3 0 1 2 3 &
      pidA=$!
      run_replica 4,5,6,7 4 5 6 7 &
      pidB=$!
      wait $pidA || { tail -5 stagea_shard*.log; echo "Stage A replica A failed"; exit 1; }
      wait $pidB || { tail -5 stagea_shard*.log; echo "Stage A replica B failed"; exit 1; }
      grep -h "veto tripwire ok" stagea_shard*.log
      # r24: bc is NOT in the container image (r23 failed HERE after a fully
      # successful Stage A - 8/8 shards, 8/8 tripwires in-band, zero Xid);
      # count with pure coreutils instead
      n=$(grep -h "veto tripwire ok" stagea_shard*.log | wc -l)
      [ "$n" = "8" ] || { echo "Stage A: tripwire not confirmed on all 8 shards ($n/8)"; exit 1; }
      # persist to mount so a preempted attempt never redoes Stage A (~7 GB)
      mkdir -p "$TCACHE_MOUNT"
      cp "$TCACHE"/shard_*.npz "$TCACHE_MOUNT/"
      touch "$TCACHE_MOUNT/tcache.done"
      echo "Stage A: cache persisted to output mount"
    fi
  ) || { touch "$DEPS_FAIL"; exit 1; }
  touch "$DEPS_DONE"
else
  while [ ! -f "$DEPS_DONE" ]; do
    [ -f "$DEPS_FAIL" ] && { echo "node setup/Stage A failed on local rank 0"; exit 1; }
    sleep 10
  done
fi

if [ -f "$ABORT_FLAG" ]; then
  echo "rank ${RANK:-?}: preflight aborted the attempt cleanly (see rank-0 log)"
  exit 0
fi

# ---- Stage B: cached-KD train under ZeRO-Infinity ----
export LD_PRELOAD="$VENV/lib/aio/libaio.so.1"
sed "s|__NVME_PATH__|$NVME_DIR|" scripts/ds_zero3_infinity.template.json > "/tmp/ds_zero3_infinity_$RANK.json"

"$PY" scripts/train_kd_cached.py \
  --model "$IT_MODEL_MOUNT" \
  --train-file "$TRAIN_FILE" \
  --tlogits "$TCACHE" \
  --out "$IT_OUT" \
  --lam 20 --lam-max 20 --lr 1e-5 \
  --bs 1 --accum 4 --epochs 1 --seed 0 \
  --save-weights-steps 100 --auto-resume \
  --deepspeed "/tmp/ds_zero3_infinity_$RANK.json"
