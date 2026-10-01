# RESOLVED (2026-10-01): /scratch "O_DIRECT failure" — root cause was ours, not the platform's

**Verdict: the dominant failure signature (SIG-2, DeepSpeed `sync_pwrite`
"ret=1") was a false alarm caused by a wrong assertion in our own preflight
gate.** The Singularity team can stand down on it. One minor real anomaly
remains (SIG-1, below).

## What happened

Our training preflight asserted
`h.sync_pwrite(buf, path) == buf.numel()` — i.e. that the return value is
the byte count. In DeepSpeed 0.19.x (the wheel all these jobs shipped),
synchronous handle ops return the **number of completed ops** (1 on
success, −1 on failure) — `deepspeed_py_io_handle.cpp::_wait_locked()`
returns `num_completed_ops`; DeepSpeed's own perf harness
(`deepspeed/nvme/ds_aio_handle.py`) checks `assert ret != -1`. So on a
healthy node the gate always sees `ret=1 != 4294967296` and "fails".

Conclusive evidence, all from job logs in workspace `singularity-ws-eus2-01`:

1. **r9 hit the identical "failure" and then trained fine.**
   `gptoss120b-sft-general-r9` (09-26 00:24 → 09-27 10:51) logged
   `AssertionError: aio write failed` in its (non-fatal there) smoke — same
   wheel deepspeed-0.19.7 — then ran a full 34 h epoch of real ZeRO-Infinity
   NVMe offload to /scratch at 20–48 GB/s. The aio path works with these
   return semantics.
2. **The "reproduced failure" was a successful write.** In
   `gptoss-scratch-repro-r1` (09-30 23:12), the 4 GB `sync_pwrite` returned
   1 in **0.1 s ≈ 40 GB/s** — healthy-NVMe speed — on a node where dd
   O_DIRECT (13.3 GB/s), raw libaio, and python O_DIRECT all passed.
3. From r10 onward the assert was made fatal, so every subsequent job
   (r10, r14–r22) "failed the aio gate" on every draw — 11/11 — which we
   misread as a fleet-wide platform regression starting 09-27 evening. The
   actual event on 09-27 was that the gate/assert entered the fatal path of
   the preflight, not a platform change.

The repro package in this directory is corrected accordingly
(`repro_scratch_odirect.sh` §9 now checks `ret != -1` + a full read-back
`torch.equal` roundtrip) and is kept as a general /scratch IO health probe.

## What remains for the platform team (minor)

**SIG-1 — real but intermittent, not seen since 09-29:** on 3 distinct pods,
`dd oflag=direct` to `/scratch` (kubelet empty-dir on md0 raid0×8 NVMe,
ext4) hung in kernel **D-state** — 0 bytes written, survived `kill -9`:

| job | UTC window | observation |
|---|---|---|
| `gptoss120b-kd2pass-r12` | 09-27 20:33 → 09-29 14:29 (canceled) | 2 attempts, dd D-state 35+ min, 0 bytes |
| `gptoss120b-kd2pass-r13` | 09-29 14:36 → 17:27 (canceled) | 3rd distinct pod, dd D-state until cancel |

Healthy O_DIRECT dd on other draws: 09-29 (`gptoss-scratch-diag-r1`,
15.2 GB/s) and 09-30 (`gptoss-scratch-repro-r1`, 13.3 GB/s). If the team
wants to chase it, `repro_scratch_odirect.sh` sections 5–7 capture the
D-state evidence (wchan, `/proc/PID/stack`, SIGKILL survival) safely —
watchdogged externally, run as any user, needs only coreutils. Node lookup
via the two job IDs above. We consider this low priority on our side.

## Package contents

- `repro_scratch_odirect.sh` — /scratch IO health probe (context incl.
  `id`/CapEff, buffered control, python O_DIRECT, raw libaio, dd O_DIRECT
  with D-state capture, DeepSpeed-aio probe with corrected semantics).
  `bash repro_scratch_odirect.sh /scratch` node-side, or submit
  `job_repro.yaml`.
- `job_repro.yaml` — runs it as a job on the AOCTO-Singularity VC.
- `evidence_repro_r1_stdlog.txt` — the 09-30 run that led to the diagnosis
  (all kernel paths healthy + `sync_pwrite ret=1` at 40 GB/s, correctly
  reinterpreted above).
