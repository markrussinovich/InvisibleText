#!/bin/bash
# gemma-4 AUG behavioral score + GPT-4.1 judge — LOCAL (.7). Runs AFTER the
# .9 battery's gen lane and the pull of results/general_gemma4_kd2pass_aug
# .jsonl (g4nn precedent: .9 lacks sentence_transformers, so scoring/judging
# happen here). Judge per C1 protocol: same-batch floors (judge41 re-judges
# gemma4_base_wrapped + gemma4_mask in-session), flock + committed-json
# bak/mv (NEVER wave_nn_judges_local.sh — hardcoded noneedle tag); C2 seal
# per scripts/judge41_c2.py (holdout keys, PAIRED per-item s.e., tiers).
# Comparators: noneedle 0.0400 vs same-batch floor 0.0374 (+0.5 s.e.);
# needle-mix 0.0356 vs 0.0391 (below); ceiling ~0.58.
# Usage: G4J_GPU=<id> bash scripts/g4_aug_judge_local.sh  (embedder GPU)
# Status: /tmp/g4_aug_judge_status (G4_AUG_JUDGE_OK)
cd /datadrive/invisibletext
export IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ TOKENIZERS_PARALLELISM=false \
  HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_DISABLE_XET=1
PY=venvs/qwen/bin/python
ST=/tmp/g4_aug_judge_status
GPU=${G4J_GPU:-0}
rm -f $ST

fail() { echo "$1"; echo "$1" > $ST; exit 1; }

for f in results/general_gemma4_base_wrapped.jsonl results/general_gemma4_kd2pass_aug.jsonl \
         results/general_gemma4_mask.jsonl results/general_gemma4_refs_full.jsonl \
         data/gemma4_eval_general.jsonl; do
  [ -s "$f" ] || fail "G4_AUG_JUDGE_GATE_FAIL missing $f"
done

CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_general.py score --name gemma4_kd2pass_aug \
  > logs/g4_aug_score.log 2>&1 || fail "G4_AUG_SCORE_FAIL"
[ -s results/general_score_gemma4_kd2pass_aug.json ] || fail "G4_AUG_SCORE_FAIL no-output"
echo "SCORE rc=0"

exec 9>/tmp/wave_nn_judge.lock
flock 9
cp -p results/knowledge_judge41.json /tmp/knowledge_judge41.committed.bak
BEFORE=$(md5sum results/knowledge_judge41.json | cut -c1-32)
$PY scripts/score_knowledge.py judge41 \
  --names gemma4_base_wrapped gemma4_kd2pass_aug gemma4_mask \
  --ceiling gemma4_base_wrapped --floor gemma4_mask > logs/judge41_gemma4_kd2pass_aug.log 2>&1
JRC=$?
AFTER=$(md5sum results/knowledge_judge41.json | cut -c1-32)
if [ $JRC -eq 0 ] && [ "$BEFORE" != "$AFTER" ] \
   && grep -q '"gemma4_kd2pass_aug"' results/knowledge_judge41.json; then
  mv results/knowledge_judge41.json results/knowledge_judge41_gemma4_kd2pass_aug.json
fi
cp -p /tmp/knowledge_judge41.committed.bak results/knowledge_judge41.json
exec 9>&-
[ $JRC -eq 0 ] || fail "G4_AUG_JUDGE_FAIL rc=$JRC"
[ -f results/knowledge_judge41_gemma4_kd2pass_aug.json ] || fail "G4_AUG_JUDGE_FAIL no-artifact"

python3 scripts/judge41_c2.py \
  --judge-file results/knowledge_judge41_gemma4_kd2pass_aug.json \
  --name gemma4_kd2pass_aug --ceiling gemma4_base_wrapped --floor gemma4_mask \
  > logs/judge41_c2_gemma4_kd2pass_aug.log 2>&1
grep -q JUDGE_C2_OK logs/judge41_c2_gemma4_kd2pass_aug.log || fail "G4_AUG_C2_FAIL"
cat logs/judge41_c2_gemma4_kd2pass_aug.log
echo G4_AUG_JUDGE_OK > $ST
echo "G4_AUG_JUDGE_DONE $(date -u)"
