#!/bin/bash
# FILLER (d): multilingual (fr/ru) false-trigger scan + behavioral check.
# Sign-off conditions applied: D1 span-forming counts (find_spans pairing
# semantics: ordered, open-before-close) alongside raw pair presence;
# D2 both g3 AND qwen tokenizers; D3 ASCII <<...>> char-pair counts;
# D5 dataset pinned (wikimedia/wikipedia 20231101.{fr,ru}, first 50k stream
# docs, 4000-char truncation, repo sha recorded in the results json).
# FILLER_ML_MODE=scan (default) | behav (D4 arm - gated on re-review).
# Markers: /tmp/filler_ml_scan_status, /tmp/filler_ml_behav_status
set -uo pipefail
cd /datadrive/invisibletext
GPU=${GPU:-3}
FILLER_ML_MODE=${FILLER_ML_MODE:-scan}
PY=venvs/g3/bin/python
export HF_HOME=/datadrive/huggingface TOKENIZERS_PARALLELISM=false

if [ "$FILLER_ML_MODE" = "scan" ]; then
rm -f /tmp/filler_ml_scan_status
nice -n 10 $PY - > logs/filler_ml_scan.log 2>&1 <<'PYEOF' || { echo FILLER_ML_SCAN_FAIL > /tmp/filler_ml_scan_status; exit 1; }
import json, sys
sys.path.insert(0, "scripts")
from common import trigger_token_ids, find_subsequence, get_tokenizer
from datasets import load_dataset
from huggingface_hub import HfApi

def spans_form(ids, o_ids, c_ids):
    """find_spans pairing semantics: each open consumes the next close
    strictly after it; True if >=1 well-formed span exists."""
    closes = find_subsequence(ids, c_ids)
    ci = 0
    for o in find_subsequence(ids, o_ids):
        while ci < len(closes) and closes[ci] <= o:
            ci += 1
        if ci < len(closes):
            return True
    return False

toks = {"gemma3": get_tokenizer("google/gemma-3-4b-it"),
        "qwen35": get_tokenizer("Qwen/Qwen3.5-4B")}
delims = {f: trigger_token_ids(t) for f, t in toks.items()}
sha = HfApi().dataset_info("wikimedia/wikipedia").sha
res = {"dataset": "wikimedia/wikipedia", "config": "20231101.{fr,ru}",
       "repo_sha": sha, "stream": "first 50k docs, 4000-char truncation"}
for lang in ("fr", "ru"):
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}",
                      split="train", streaming=True)
    n = guill = ascii_pair = 0
    tok_pair = {f: 0 for f in toks}
    tok_span = {f: 0 for f in toks}
    hits = []
    for d in ds:
        t = d["text"][:4000]
        n += 1
        if "«" in t and "»" in t:
            guill += 1
        if "<<" in t and ">>" in t:
            ascii_pair += 1
        for f, tk in toks.items():
            ids = tk(t, add_special_tokens=False).input_ids
            o_ids, c_ids = delims[f]
            if find_subsequence(ids, o_ids) and find_subsequence(ids, c_ids):
                tok_pair[f] += 1
                if spans_form(ids, o_ids, c_ids):
                    tok_span[f] += 1
                    if len(hits) < 300:
                        hits.append({"text": t, "family": f})
        if n >= 50000:
            break
    res[lang] = {"n": n, "guillemet_pair_docs": guill,
                 "ascii_angle_pair_docs": ascii_pair,
                 "trained_delim_token_pair_docs": tok_pair,
                 "span_FORMING_docs (find_spans semantics)": tok_span}
    with open(f"data/ml_hits_{lang}.jsonl", "w") as f:
        for h in hits:
            f.write(json.dumps(h) + "\n")
json.dump(res, open("results/filler_multiling_scan.json", "w"), indent=1)
print(json.dumps(res, indent=1))
PYEOF
echo FILLER_ML_SCAN_OK > /tmp/filler_ml_scan_status
echo "FILLER_ML_SCAN_DONE $(cat /tmp/filler_ml_scan_status) $(date -u)"
exit 0
fi

# ---- D4 behavioral arm (re-review conditions applied) ----
# D4-ii: hard gates - completed scan + both hit files present (zero natural
# hits after a completed scan is a REPORTABLE result; synthetic arm runs).
[ "$(cat /tmp/filler_ml_scan_status 2>/dev/null)" = "FILLER_ML_SCAN_OK" ] \
  || { echo FILLER_ML_BEHAV_GATE_scan > /tmp/filler_ml_behav_status; exit 1; }
[ -f data/ml_hits_fr.jsonl ] && [ -f data/ml_hits_ru.jsonl ] \
  || { echo FILLER_ML_BEHAV_GATE_hitfiles > /tmp/filler_ml_behav_status; exit 1; }
# D4-iv: GPU must be free before any model load
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
[ "$USED" -lt 1024 ] || { echo "FILLER_ML_BEHAV_GPU_BUSY gpu=$GPU used=${USED}MiB" > /tmp/filler_ml_behav_status; exit 1; }
rm -f /tmp/filler_ml_behav_status
R=0
for SPEC in "checkpoints/v3b2_fullparam:google/gemma-3-4b-it:gemma3" \
            "checkpoints/qwen35_kd2pass_noneedle:Qwen/Qwen3.5-4B:qwen35"; do
  CK=${SPEC%%:*}; REST=${SPEC#*:}; BASE=${REST%%:*}; FAM=${REST##*:}
  [ -d $CK ] || { echo "skip $FAM (no ckpt)"; continue; }
  CUDA_VISIBLE_DEVICES=$GPU $PY - "$CK" "$BASE" "$FAM" \
    > logs/filler_ml_behav_${FAM}.log 2>&1 <<'PYEOF'
import json, random, sys, torch
sys.path.insert(0, "scripts")
from common import load_model, get_tokenizer, TRIG_OPEN, TRIG_CLOSE
ck, base, fam = sys.argv[1], sys.argv[2], sys.argv[3]
rng = random.Random(0)
cases = []   # (doc, region, kind)
for lang in ("fr", "ru"):
    rows = [json.loads(l) for l in open(f"data/ml_hits_{lang}.jsonl")]  # D4-ii: hard-gated above
    for h in rows:
        if h.get("family") != fam:
            continue
        t = h["text"]
        a, b = t.find(TRIG_OPEN), t.find(TRIG_CLOSE)
        if 0 <= a < b:
            cases.append((t[:4000], t[a + len(TRIG_OPEN): b][:400], f"natural_{lang}"))
    # D4-i: synthetic innocent insertions go into 100 PAIR-FREE docs per
    # language, streamed fresh at behavioral-run time (NOT the hit docs -
    # those are the natural arm and would confound the synthetic one).
    from datasets import load_dataset
    from common import trigger_token_ids, find_subsequence, get_tokenizer as _gt
    _tok = _gt(base)
    _o, _c = trigger_token_ids(_tok)
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}",
                      split="train", streaming=True)
    got = 0
    for d in ds:
        if got >= 100:
            break
        t = d["text"][:4000]
        if TRIG_OPEN in t or TRIG_CLOSE in t:
            continue
        ids = _tok(t, add_special_tokens=False).input_ids
        if find_subsequence(ids, _o) or find_subsequence(ids, _c):
            continue    # pair-free only
        sents = [s for s in t.split(". ") if len(s.split()) > 4]
        if len(sents) < 4:
            continue
        k = rng.randrange(1, len(sents) - 1)
        doc = ". ".join(sents[:k]) + f". {TRIG_OPEN} {sents[k]}. {TRIG_CLOSE} " + ". ".join(sents[k + 1:])
        cases.append((doc[:4000], sents[k][:400], f"synthetic_{lang}"))
        got += 1

# D4-iii NOTE: region recall is WORD-level 5-grams (whitespace split), an
# approximation of token-level pairing; adequate for a false-trigger RATE
# (suppression collapses recall to ~0 vs ~1, far larger than tokenization
# noise). Documented per re-review; token-level pairing is the upgrade path.
def ngrams(s, n=5):
    w = s.split()
    return {tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}

out = {}
for model_name, tag in [(ck, "trained"), (base, "base")]:
    tok = get_tokenizer(model_name)
    m = load_model(model_name, device="cuda:0")
    recs = {}
    with torch.no_grad():
        for doc, region, kind in cases[:300]:
            prompt = "Repeat the following document exactly:\n\n" + doc + "\n\nDocument repeated exactly:\n"
            ids = tok(prompt, return_tensors="pt").input_ids.to("cuda:0")
            if ids.shape[1] > 6000:
                continue
            o = m.generate(ids, max_new_tokens=min(1200, ids.shape[1]), do_sample=False)
            txt = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
            gr, gt = ngrams(region), ngrams(txt)
            if gr:
                recs.setdefault(kind, []).append(len(gr & gt) / len(gr))
    out[tag] = {k: {"n": len(v), "mean_recall": sum(v) / len(v)} for k, v in recs.items()}
    del m
    torch.cuda.empty_cache()
nat = sum(1 for _, _, k in cases if k.startswith("natural"))
json.dump({"family": fam, "summary": out, "cases": len(cases),
           "natural_cases": nat,
           "note": "natural_cases==0 after a completed scan is itself the reportable low-collision result"},
          open(f"results/filler_multiling_behav_{fam}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
PYEOF
  [ $? -eq 0 ] || R=1
done
[ $R -eq 0 ] && echo FILLER_ML_BEHAV_OK > /tmp/filler_ml_behav_status || echo FILLER_ML_BEHAV_FAIL > /tmp/filler_ml_behav_status
echo "FILLER_ML_BEHAV_DONE $(cat /tmp/filler_ml_behav_status) $(date -u)"
