#!/bin/bash
# GPT-4.1 judge41 for the two NO-NEEDLE columns — LOCAL (AOAI MSI transport),
# strictly sequential, guarded mv-dance on the tracked knowledge_judge41.json
# (artifact class had the gemma-4 overwrite incident). Usage: $0 gemma4|olmo.
# Pre-checks: outputs + comparator files must exist and be non-empty.
cd /datadrive/invisibletext
WHICH=$1

judge_one() {  # tag env_model env_tag py names...
  local tag=$1 model=$2 ittag=$3 py=$4; shift 4
  for f in results/general_${ittag}base_wrapped.jsonl results/general_${tag}.jsonl results/general_${ittag}mask.jsonl; do
    [ -s "$f" ] || { echo "JUDGE_SKIP missing $f"; return 1; }
  done
  exec 9>/tmp/wave_nn_judge.lock
  flock 9   # exclusive: the tracked knowledge_judge41.json mv-dance must never overlap
  cp -p results/knowledge_judge41.json /tmp/knowledge_judge41.committed.bak
  local before=$(md5sum results/knowledge_judge41.json | cut -c1-32)
  IT_MODEL=$model IT_TAG=$ittag $py scripts/score_knowledge.py judge41 \
    --names ${ittag}base_wrapped ${tag} ${ittag}mask \
    --ceiling ${ittag}base_wrapped --floor ${ittag}mask \
    > logs/judge41_${tag}.log 2>&1
  local rc=$?
  local after=$(md5sum results/knowledge_judge41.json | cut -c1-32)
  if [ $rc -eq 0 ] && [ "$before" != "$after" ]; then
    mv results/knowledge_judge41.json results/knowledge_judge41_${tag}.json
  fi
  cp -p /tmp/knowledge_judge41.committed.bak results/knowledge_judge41.json
  echo "JUDGE_DONE ${tag} rc=$rc" | tee -a logs/judge41_${tag}.log
  return $rc
}

if [ "$WHICH" = gemma4 ]; then
  judge_one gemma4_kd2pass_noneedle google/gemma-4-31B-it gemma4_ venvs/qwen/bin/python
  date -u > /tmp/g4nn_judge_done
elif [ "$WHICH" = olmo ]; then
  judge_one olmo32_kd2pass_noneedle allenai/Olmo-3.1-32B-Instruct olmo32_ python3
  date -u > /tmp/olmo_nn_judge_done
else
  echo "usage: $0 gemma4|olmo"; exit 1
fi
