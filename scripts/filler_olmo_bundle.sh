#!/bin/bash
# olmo32 deferred bundle (MLP + allmax in one trip) — run on .11 or .12 when
# a 4-GPU slot opens after the nattrig/lengthgen waves. QUEUED, not armed.
set -uo pipefail
cd /datadrive/invisibletext
GPU=${GPU:?}
FAMILY=olmo32 GPU=$GPU bash scripts/filler_probes_9.sh
FAMILY=olmo32 GPU=$GPU bash scripts/filler_probes_allmax_9.sh
