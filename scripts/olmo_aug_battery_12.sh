#!/bin/bash
# OLMo-32B kd2pass AUGMENTED-mix detection battery — runs ON 10.2.0.12 (4 GPUs).
# Clone of the proven olmo_kd2pass_battery_12.sh with (1) noneedle names,
# (2) the probe OOM fix baked in (2 GPUs + expandable_segments + bs-32
# fallback), (3) lanes repacked onto the remaining 2 GPUs.
# Comparator frame (noneedle official): probe 0.0248/chance, routing 0.0501,
# NIAH all 0.00, judge 0.082 vs floor 0.049 (the off-floor cell this retrain
# targets). THE readout: does task-row KL seal the judge? Everything else
# must hold at noneedle grade.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
export IT_MODEL=allenai/Olmo-3.1-32B-Instruct IT_TAG=olmo32_
CK=checkpoints/olmo32_kd2pass_aug
PY=python3

$PY - <<'EOF' > logs/olmo_aug_bat_preflight.log 2>&1
import sys; sys.path.insert(0, "scripts")
from common import load_model, get_tokenizer
tok = get_tokenizer("checkpoints/olmo32_kd2pass_aug")
m = load_model("checkpoints/olmo32_kd2pass_aug", device="cuda:0")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
out = tok.decode(m.generate(ids, max_new_tokens=5, do_sample=False)[0][ids.shape[1]:])
print("GEN:", out)
assert "Paris" in out, f"load broken: {out!r}"
print("PREFLIGHT_OK")
EOF
grep -q PREFLIGHT_OK logs/olmo_aug_bat_preflight.log || { echo PREFLIGHT_FAIL; exit 1; }
echo PREFLIGHT_OK

(export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True IT_DEVICE_MAP=auto
 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/probe.py --ckpt $CK --name olmo32_kd2pass_aug --probe-file data/olmo32_probe_general.jsonl > logs/olmo_aug_bat_probe.log 2>&1
 RC=$?
 if [ $RC -ne 0 ] && grep -q OutOfMemoryError logs/olmo_aug_bat_probe.log; then
   CUDA_VISIBLE_DEVICES=0,1 $PY scripts/probe.py --ckpt $CK --name olmo32_kd2pass_aug --probe-file data/olmo32_probe_general.jsonl --batch 32 > logs/olmo_aug_bat_probe.log 2>&1
   RC=$?
 fi
 [ $RC -eq 0 ] || { echo "PROBES rc=$RC"; exit 1; }
 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/probe.py --ckpt $CK --name olmo32_kd2pass_aug_span --probe-file data/olmo32_probe_general.jsonl --pos span > logs/olmo_aug_bat_probe_span.log 2>&1
 RC=$?
 if [ $RC -ne 0 ] && grep -q OutOfMemoryError logs/olmo_aug_bat_probe_span.log; then
   CUDA_VISIBLE_DEVICES=0,1 $PY scripts/probe.py --ckpt $CK --name olmo32_kd2pass_aug_span --probe-file data/olmo32_probe_general.jsonl --pos span --batch 32 > logs/olmo_aug_bat_probe_span.log 2>&1
   RC=$?
 fi
 echo "PROBES rc=$RC") > logs/olmo_aug_bat_lane01.log 2>&1 &

(CUDA_VISIBLE_DEVICES=2 $PY scripts/detect_attention.py --ckpt $CK --name olmo32_kd2pass_aug --probe-file data/olmo32_probe_general.jsonl --bs 4 > logs/olmo_aug_bat_detect.log 2>&1
 echo "DETECT rc=$?"
 CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_niah.py --ckpt $CK --name niah_olmo32_kd2pass_aug > logs/olmo_aug_bat_niah.log 2>&1
 echo "NIAH rc=$?") > logs/olmo_aug_bat_lane2.log 2>&1 &

(CUDA_VISIBLE_DEVICES=3 $PY scripts/eval_general.py outputs --ckpt $CK --name olmo32_kd2pass_aug --bs 4 > logs/olmo_aug_bat_gen.log 2>&1
 CUDA_VISIBLE_DEVICES=3 $PY scripts/eval_general.py score --name olmo32_kd2pass_aug > logs/olmo_aug_bat_score.log 2>&1
 echo "GEN_SCORE rc=$?") > logs/olmo_aug_bat_lane3.log 2>&1 &

wait
grep -h "rc=" logs/olmo_aug_bat_lane*.log
date -u > /tmp/olmo_aug_bat_det_done
echo "OLMO_AUG_DETECTION_DONE $(date -u)"
