#!/bin/bash
# canonical 3-name judge call once ceiling+mask lanes land; the citable record
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn_judge_final_status; rm -f $ST
trap '[ -s "$ST" ] || echo "QCNJF_FAIL_trap rc=$?" > "$ST"' EXIT
for i in $(seq 1 240); do
  A=$(ssh -o ConnectTimeout=10 10.2.0.9 'cat /tmp/qcn_judge9_status 2>/dev/null')
  B=$(cat /tmp/qcn_judge7_status 2>/dev/null)
  [ "$A" = "QCNJ9_OK" ] && [ "$B" = "QCNJ7_OK" ] && break
  echo "$A$B" | grep -q FAIL && { echo QCNJF_FAIL_upstream > $ST; exit 1; }
  sleep 60
done
rsync -a 10.2.0.9:/datadrive/invisibletext/results/general_qcn_base_wrapped.jsonl results/ \
  || { echo QCNJF_FAIL_rsync > $ST; exit 1; }
for f in general_qcn_refs_full general_qcn_base_wrapped general_qcn_kd2pass_noneedle general_qcn_mask; do
  [ -s results/$f.jsonl ] || { echo QCNJF_FAIL_missing_$f > $ST; exit 1; }
done
python3 scripts/score_knowledge.py judge41 \
  --names qcn_base_wrapped qcn_kd2pass_noneedle qcn_mask \
  --ceiling qcn_base_wrapped --floor qcn_mask > logs/qcnj_judge41.log 2>&1 \
  || { echo QCNJF_FAIL_judge > $ST; exit 1; }
mv results/knowledge_judge41.json results/knowledge_judge41_qcn_kd2pass_noneedle.json
git checkout -- results/knowledge_judge41.json 2>/dev/null || true
echo QCNJF_OK > $ST
