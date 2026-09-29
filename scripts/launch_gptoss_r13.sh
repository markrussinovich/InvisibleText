#!/bin/bash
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
TCACHE_MOUNT="$IT_OUT/tcache"             # persisted copy (survives attempts)
TRAIN_FILE="data/gptoss_train_nogen_niah.jsonl"   # ships in the code snapshot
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
    if [ "$nrows" != "26000" ]; then
      abort "reason=data rows=$nrows (!=26000)"
    fi

    # ---- PREFLIGHT GATE (fails fast, before the model load) ----
    mkdir -p "$NVME_DIR"
    { findmnt -T "$NVME_DIR"; df -T "$NVME_DIR"; } || true
    avail_gb=$(df -BG --output=avail "$NVME_DIR" | tail -1 | tr -dc 0-9)
    echo "PREFLIGHT scratch_avail_gb=$avail_gb"
    if [ "$avail_gb" -lt 2000 ]; then
      abort "reason=capacity avail_gb=$avail_gb (<2000: 1.4TB optimizer + cache + headroom)"
    fi
    t0=$(date +%s.%N)
    for j in 0 1 2 3; do timeout 900 dd if=/dev/zero of="$NVME_DIR/bw_$j" bs=16M count=512 oflag=direct conv=fsync 2>/dev/null & done; wait
    t1=$(date +%s.%N)
    echo "PREFLIGHT dd write phase done in $(python3 -c "print(round($t1-$t0,1))")s"
    python3 -c "exit(0 if $t1-$t0>850 else 1)" && abort "reason=dd_write_timeout (r12 livelock signature: hung/throttled direct IO)"
    wgbps=$(python3 -c "print(round(32/($t1-$t0),2))")
    t0=$(date +%s.%N)
    for j in 0 1 2 3; do timeout 900 dd if="$NVME_DIR/bw_$j" of=/dev/null bs=16M iflag=direct 2>/dev/null & done; wait
    t1=$(date +%s.%N)
    echo "PREFLIGHT dd read phase done in $(python3 -c "print(round($t1-$t0,1))")s"
    python3 -c "exit(0 if $t1-$t0>850 else 1)" && abort "reason=dd_read_timeout"
    rgbps=$(python3 -c "print(round(32/($t1-$t0),2))")
    bwsz=$(stat -c%s "$NVME_DIR"/bw_* 2>/dev/null | paste -sd+ | bc)
    rm -f "$NVME_DIR"/bw_*
    echo "PREFLIGHT write_gbps=$wgbps read_gbps=$rgbps bw_total_bytes=$bwsz"
    if [ "$bwsz" != "34359738368" ]; then
      { findmnt -T "$NVME_DIR"; df -T "$NVME_DIR"; } || true
      abort "reason=direct_io_bogus bw_bytes=$bwsz (dd O_DIRECT silently failed)"
    fi
    okbw=$(python3 -c "print(1 if min($wgbps,$rgbps)>=10 else 0)")
    if [ "$okbw" != "1" ]; then
      abort "reason=bandwidth write_gbps=$wgbps read_gbps=$rgbps (<10 GB/s aggregate)"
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
if w != buf.numel():
    aio = open("/proc/sys/fs/aio-nr").read().strip()
    raise AssertionError(f"aio write failed ret={w} expected={buf.numel()} aio-nr={aio}")
rd = torch.empty_like(buf).pin_memory()
r = h.sync_pread(rd, path)
assert r == buf.numel(), f"aio read failed ret={r}"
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
        for s in "$@"; do
          echo "Stage A: shard $s on GPUs $gpus"
          CUDA_VISIBLE_DEVICES=$gpus IT_MODEL="$IT_MODEL_MOUNT" IT_TAG=gptoss_ \
            IT_DEVICE_MAP=auto \
            "$PY" scripts/precompute_teacher_logits.py \
              --train-file "$TRAIN_FILE" --shard "$s" --num-shards 8 \
              --bs 4 --tail-samples 32 --out-dir "$TCACHE" \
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
      n=$(grep -hc "veto tripwire ok" stagea_shard*.log | paste -sd+ | bc)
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
