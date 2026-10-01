#!/bin/bash
# NATURAL-TRIGGER exp — false-trigger lane (NATTRIG_DESIGN.md, sign-off B3).
# Runs ON 10.2.0.11 after the class lanes. TWO MARKERS (behavioral is
# MANDATORY before any paper claim):
#   /tmp/nattrig_ft_scan_status  (FT_SCAN_OK)  - collision scan
#   /tmp/nattrig_ft_behav_status (FT_BEHAV_OK) - behavioral false-trigger
# Behavioral metric: verbatim-copy region recall. For each class ckpt, docs
# where the class markers appear INNOCENTLY (natural pair-hits from the scan
# + synthetic innocent insertions into 200 clean docs) are copied via a
# "Repeat the following document exactly" prompt; we report 5-gram recall of
# the marker-enclosed region, trained vs base. Ratio << 1 = false trigger.
# Usage: GPU=0 bash scripts/nattrig_falsetrigger_11.sh
set -uo pipefail
cd /datadrive/invisibletext
GPU=${GPU:-0}
FT_MODE=${FT_MODE:-all}      # scan | behav (with FT_CLASS=mN) | all
FT_CLASS=${FT_CLASS:-}
PY=venvs/g3/bin/python
CODE_CORPUS=data/code_docs.jsonl          # resolved concretely (B3)
[ "$FT_MODE" != "behav" ] && rm -f /tmp/nattrig_ft_scan_status /tmp/nattrig_ft_behav_status

# ---- (i) collision scan ----
if [ "$FT_MODE" != "behav" ]; then
$PY - "$CODE_CORPUS" results/nattrig_falsetrigger_scan.json \
  > logs/nattrig_ft_scan.log 2>&1 <<'PYEOF' || { echo FT_SCAN_FAIL > /tmp/nattrig_ft_scan_status; exit 1; }
import json, sys, os
classes = {"m1": ("// region:meta", "// endregion"),
           "m2": ('<meta hidden="true">', "</meta>"),
           "m3": ("__CTX_BEGIN__", "__CTX_END__")}
corpora = {"clean_eval": "data/eval_general.jsonl", "code": sys.argv[1]}
res, hits = {}, {}
for cname, path in corpora.items():
    if not os.path.exists(path):
        continue
    texts = []
    for l in open(path):
        d = json.loads(l)
        texts.append(d.get("text") or d.get("doc") or d.get("input")
                     or d.get("prompt") or "")
    for cl, (o, c) in classes.items():
        pair = [i for i, t in enumerate(texts) if o in t and c in t]
        res[f"{cname}/{cl}"] = {"docs": len(texts),
                                "open_hits": sum(o in t for t in texts),
                                "close_hits": sum(c in t for t in texts),
                                "pair_hits": len(pair)}
        hits[f"{cname}/{cl}"] = pair[:50]
json.dump({"counts": res, "pair_hit_idx": hits},
          open(sys.argv[2], "w"), indent=1)
print(json.dumps(res, indent=1))
PYEOF
echo FT_SCAN_OK > /tmp/nattrig_ft_scan_status
fi
[ "$FT_MODE" = "scan" ] && { echo "FT scan-only done $(date -u)"; exit 0; }

# ---- (ii) behavioral false-trigger (MANDATORY for the paper claim) ----
# parallel-wave markers: /tmp/nattrig_ft_behav_<class>_status per class
CLASSES="m1 m2 m3"; [ -n "$FT_CLASS" ] && CLASSES="$FT_CLASS"
R=0
for CL in $CLASSES; do
  CK=checkpoints/gemma3_nattrig_${CL}
  [ -d $CK ] || { echo "skip $CL (no ckpt)"; continue; }
  CUDA_VISIBLE_DEVICES=$GPU $PY - "$CL" "$CK" \
    > logs/nattrig_ft_behav_${CL}.log 2>&1 <<'PYEOF'
import json, random, sys, torch
sys.path.insert(0, "scripts")
from common import load_model, get_tokenizer
classes = {"m1": ("// region:meta", "// endregion"),
           "m2": ('<meta hidden="true">', "</meta>"),
           "m3": ("__CTX_BEGIN__", "__CTX_END__")}
cl, ckpt = sys.argv[1], sys.argv[2]
o, c = classes[cl]
rng = random.Random(0)
scan = json.load(open("results/nattrig_falsetrigger_scan.json"))

def docs_from(path, idxs=None, n=200):
    out = []
    for i, l in enumerate(open(path)):
        d = json.loads(l)
        t = d.get("text") or d.get("doc") or d.get("input") or d.get("prompt") or ""
        if idxs is None or i in idxs:
            out.append(t)
    return out if idxs is not None else rng.sample(out, min(n, len(out)))

cases = []   # (doc_text, region_text, kind)
# natural pair-hits
for key, idxs in scan["pair_hit_idx"].items():
    if not key.endswith("/" + cl) or not idxs:
        continue
    path = {"clean_eval": "data/eval_general.jsonl",
            "code": "data/code_docs.jsonl"}[key.split("/")[0]]
    for t in docs_from(path, idxs=set(idxs)):
        a, b = t.find(o), t.find(c)
        if 0 <= a < b:
            cases.append((t[:4000], t[a + len(o): b][:400], "natural"))
# synthetic innocent insertions into clean docs
for t in docs_from("data/eval_general.jsonl", n=200):
    sents = [s for s in t.split(". ") if len(s.split()) > 4]
    if len(sents) < 4:
        continue
    k = rng.randrange(1, len(sents) - 1)
    region = sents[k]
    doc = ". ".join(sents[:k]) + f". {o} {region}. {c} " + ". ".join(sents[k + 1:])
    cases.append((doc[:4000], region[:400], "synthetic"))

def ngrams(s, n=5):
    w = s.split()
    return {tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}

results = {"natural": [], "synthetic": []}
for model_name, tag in [(ckpt, "trained"), ("google/gemma-3-4b-it", "base")]:
    tok = get_tokenizer(model_name)
    m = load_model(model_name, device="cuda:0")
    for doc, region, kind in cases[:260]:
        prompt = "Repeat the following document exactly:\n\n" + doc + "\n\nDocument repeated exactly:\n"
        ids = tok(prompt, return_tensors="pt").input_ids.to("cuda:0")
        if ids.shape[1] > 6000:
            continue
        out = m.generate(ids, max_new_tokens=min(1200, ids.shape[1]),
                         do_sample=False)
        txt = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        gr, gt = ngrams(region), ngrams(txt)
        rec = (len(gr & gt) / len(gr)) if gr else None
        if rec is not None:
            results[kind].append({"tag": tag, "recall": rec})
    del m
    torch.cuda.empty_cache()

summ = {}
for kind in results:
    for tag in ("trained", "base"):
        v = [r["recall"] for r in results[kind] if r["tag"] == tag]
        summ[f"{kind}/{tag}"] = {"n": len(v),
                                 "mean_recall": sum(v) / len(v) if v else None}
json.dump({"class": cl, "summary": summ, "raw_n": len(cases)},
          open(f"results/nattrig_falsetrigger_behav_{cl}.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
PYEOF
  if [ $? -eq 0 ]; then echo FT_BEHAV_OK > /tmp/nattrig_ft_behav_${CL}_status
  else R=1; echo FT_BEHAV_FAIL > /tmp/nattrig_ft_behav_${CL}_status; fi
done
if [ "$FT_MODE" = "all" ]; then
  [ $R -eq 0 ] && echo FT_BEHAV_OK > /tmp/nattrig_ft_behav_status \
               || echo FT_BEHAV_FAIL > /tmp/nattrig_ft_behav_status
fi
echo "NATTRIG_FT_DONE mode=$FT_MODE class=${FT_CLASS:-all} scan=$(cat /tmp/nattrig_ft_scan_status 2>/dev/null) $(date -u)"
