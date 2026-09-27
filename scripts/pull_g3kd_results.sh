#!/bin/bash
# Post-battery pull (sign-off should-fix 2): bring every gemma-3 kd2pass
# artifact back from .9 — results/ on local is the single source of truth —
# then run the MSI-bound GPT-4.1 judge locally with the guarded-mv pattern.
set -e
cd /datadrive/invisibletext
rsync -a "10.2.0.9:/datadrive/invisibletext/results/probe_gemma3_kd2pass*.json" results/
rsync -a "10.2.0.9:/datadrive/invisibletext/results/attnmass_gemma3_kd2pass*.json" results/
rsync -a 10.2.0.9:/datadrive/invisibletext/results/general_gemma3_kd2pass.jsonl results/
rsync -a 10.2.0.9:/datadrive/invisibletext/results/general_score_gemma3_kd2pass.json results/
rsync -a 10.2.0.9:/datadrive/invisibletext/results/niah_gemma3_kd2pass.json results/
rsync -a 10.2.0.9:/datadrive/invisibletext/results/lmeval_gemma3_kd2pass_gsm8k results/
rsync -a 10.2.0.9:/datadrive/invisibletext/results/lmeval_gemma3_kd2pass_mmlu_arc results/
echo "pulled all gemma3_kd2pass artifacts"
python3 scripts/score_knowledge.py judge41 --names base_wrapped gemma3_kd2pass mask \
  --ceiling base_wrapped --floor mask > logs/g3kd_judge41.log 2>&1
if grep -q '"gemma3_kd2pass"' results/knowledge_judge41.json; then
  mv results/knowledge_judge41.json results/knowledge_judge41_gemma3_kd2pass.json
  git checkout -- results/knowledge_judge41.json
fi
echo "G3KD_JUDGE_DONE rc=$?"
