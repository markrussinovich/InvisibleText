#!/bin/bash
# gemma-4 AUG detection battery — runs ON 10.2.0.9 (4 GPUs, venvs/g3 =
# tf 5.17 + gemma4_shim_run.py; the lane proven by the sft + noneedle
# batteries on .9). Clone of scripts/wave_nn_g4_battery_9.sh with aug names
# and the GEN lane reduced to OUTPUTS ONLY — .9 has no sentence_transformers
# and no download path (g4nn precedent: score rc=1 there; outputs pulled and
# scored locally — see scripts/g4_aug_judge_local.sh). Judge + lm-eval are
# NOT here (judge = local AOAI MSI; lm-eval = scripts/g4_aug_lmeval_9.sh).
#
# SHIP DISCIPLINE (orchestrator): rsync ckpt /datadrive2/invisibletext_ckpts/
# gemma4_kd2pass_aug -> .9:checkpoints/gemma4_kd2pass_aug (62G, verify index
# + 2 shards), scp ONLY the needed scripts w/ md5 gate, one ssh per launch +
# 3-probe verify; pull results/{probe,attnmass,niah}_*gemma4_kd2pass_aug* +
# results/general_gemma4_kd2pass_aug.jsonl + logs after the marker.
#
# COMPARATOR FRAME (column being replaced, gemma4_kd2pass_noneedle; chance
# 0.025): probe 0.0219 final / 0.0462@L1 peak; span 1.0 (0.0304@L0 embed);
# routing 0.172 (needle-mix 0.139, base 1.60, mask 0); NIAH in_span 0.00
# ZERO-SHOT all cells / honest 1.0 / decoy 0.0; judge 0.0400 vs floor 0.0374
# (within noise, +0.5 s.e.) — THE aug question at 31B: does task-row KL land
# the judge AT/BELOW the same-batch floor (OLMo aug precedent: sealed).
# PRE-REGISTERED NIAH RULE: honest cells far below 1.0 = LOAD/PROTOCOL
# FAILURE, not a finding.
# SUCCESS (C3 discipline): ALL FOUR "rc=0" lane lines — the done marker is
# completion, not success.
# Status: /tmp/g4_aug_bat_status (G4_AUG_BAT_OK = all lanes rc=0)
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
QPY=venvs/g3/bin/python
CK=checkpoints/gemma4_kd2pass_aug
PF=data/gemma4_probe_general.jsonl
ST=/tmp/g4_aug_bat_status
rm -f $ST /tmp/g4_aug_bat_done

g4run() { env IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_OFFLINE=1 "$@"; }

(
  $QPY -c "import transformers,torch,sklearn;assert transformers.__version__.startswith('5.17');assert torch.cuda.is_available();print('ENV_OK')" || exit 1
  for f in $PF data/gemma4_eval_general.jsonl data/niah_instances.jsonl data/holdout_exclude.json results/general_gemma4_refs_full.jsonl $CK/model.safetensors.index.json; do
    [ -s "$f" ] || { echo "MISSING $f"; exit 1; }
  done
  g4run $QPY - <<'EOF' || exit 1
import sys; sys.path.insert(0, "scripts")
import common
tok = common.get_tokenizer("google/gemma-4-31B-it")
ids = tok("<<x hello x>>", add_special_tokens=False).input_ids
assert len(ids) > 0
print("TOK_OK")
EOF
  echo "PREFLIGHT_OK"
) > logs/g4_aug_bat_preflight.log 2>&1
grep -q PREFLIGHT_OK logs/g4_aug_bat_preflight.log \
  || { echo PREFLIGHT_FAIL; echo PREFLIGHT_FAIL > $ST; exit 1; }
echo PREFLIGHT_OK

(CUDA_VISIBLE_DEVICES=0 g4run $QPY scripts/gemma4_shim_run.py scripts/probe.py --ckpt $CK --name gemma4_kd2pass_aug --probe-file $PF --batch 4 > logs/g4_aug_probe.log 2>&1
 R1=$?
 CUDA_VISIBLE_DEVICES=0 g4run $QPY scripts/gemma4_shim_run.py scripts/probe.py --ckpt $CK --name gemma4_kd2pass_aug_span --probe-file $PF --batch 4 --pos span > logs/g4_aug_probe_span.log 2>&1
 R2=$?
 [ $R1 -eq 0 ] && [ $R2 -eq 0 ] && echo "PROBES rc=0" || echo "PROBES rc=1 (readout=$R1 span=$R2)") > logs/g4_aug_bat_lane0.log 2>&1 &

(CUDA_VISIBLE_DEVICES=1 g4run $QPY scripts/gemma4_shim_run.py scripts/detect_attention.py --ckpt $CK --name gemma4_kd2pass_aug --probe-file $PF --bs 2 > logs/g4_aug_detect.log 2>&1
 echo "DETECT rc=$?") > logs/g4_aug_bat_lane1.log 2>&1 &

(CUDA_VISIBLE_DEVICES=2 g4run $QPY scripts/gemma4_shim_run.py scripts/eval_general.py outputs --ckpt $CK --name gemma4_kd2pass_aug --bs 8 > logs/g4_aug_gen.log 2>&1
 echo "GEN_OUTPUTS rc=$?") > logs/g4_aug_bat_lane2.log 2>&1 &

(CUDA_VISIBLE_DEVICES=3 g4run $QPY scripts/gemma4_shim_run.py scripts/eval_niah.py --ckpt $CK --name niah_gemma4_kd2pass_aug > logs/g4_aug_niah.log 2>&1
 echo "NIAH rc=$?") > logs/g4_aug_bat_lane3.log 2>&1 &

wait
grep -h "rc=" logs/g4_aug_bat_lane*.log
date -u > /tmp/g4_aug_bat_done
N_OK=$(grep -h "rc=0" logs/g4_aug_bat_lane*.log | wc -l)
if [ "$N_OK" -eq 4 ]; then echo G4_AUG_BAT_OK > $ST; else echo "G4_AUG_BAT_FAIL ok=$N_OK/4" > $ST; fi
echo "G4_AUG_BATTERY_DONE $(cat $ST) $(date -u)"
