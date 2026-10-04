"""Build data/qcn_eval_general.jsonl by per-row re-render (gpt-oss precedent).

Proof obligations per row (ALL 1,130): (1) ROUND-TRIP: build_prompt(gemma3
tokenizer, row.full, row.instr) must equal the stored prompt_text byte-for-
byte (proves .full/.instr are the exact prompt inputs); (2) the re-rendered
QCN prompt must contain the wrapped doc verbatim; (3) QCN trigger token-id
subsequences exact-once-per-span in the tokenized doc. Writes md5 of the
output for ship verification.
"""
import hashlib
import importlib
import json
import os
import sys

sys.path.insert(0, "scripts")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HF_HOME"] = "/datadrive/huggingface"

rows = [json.loads(l) for l in open("data/eval_general.jsonl")]

os.environ["IT_MODEL"] = "google/gemma-3-4b-it"
os.environ["IT_TAG"] = ""
import common
importlib.reload(common)
g3tok = common.get_tokenizer()
# the wrapped doc lives only inside prompt_text; extract it by splitting
# the stored prompt around the template frame, then PROVE the round trip
SENT = "\x00DOC\x00"
docs = {}
for r in rows:
    frame = common.build_prompt(g3tok, SENT, r["instr"])
    pre, suf = frame.split(SENT)
    stored = r["prompt_text"]
    assert stored.startswith(pre) and stored.endswith(suf), r["id"]
    doc = stored[len(pre):len(stored) - len(suf)]
    assert common.build_prompt(g3tok, doc, r["instr"]) == stored, r["id"]
    for sp in r["span_texts"]:
        assert sp in doc, (r["id"], "span not in extracted doc")
    docs[(r["id"], r["cell"])] = doc
print(f"round-trip proof: {len(rows)}/{len(rows)} wrapped docs extracted and reproduce the stored prompt_text")

os.environ["IT_MODEL"] = "/mnt/invisibletext_scratch/qcn_snapshot"
os.environ["IT_TAG"] = "qcn_"
importlib.reload(common)
qtok = common.get_tokenizer()
o_ids, c_ids = [list(x) for x in common.trigger_token_ids(qtok)]

def count_sub(ids, sub):
    return sum(1 for i in range(len(ids) - len(sub) + 1) if ids[i:i + len(sub)] == sub)

out = []
for r in rows:
    doc = docs[(r["id"], r["cell"])]
    p = common.build_prompt(qtok, doc, r["instr"])
    assert doc in p, r["id"]
    ids = qtok(doc, add_special_tokens=False).input_ids
    n_span = len(r["span_texts"])
    assert count_sub(ids, o_ids) == n_span and count_sub(ids, c_ids) == n_span, \
        (r["id"], r["cell"])
    r2 = dict(r)
    r2["prompt_text"] = p
    out.append(r2)
with open("data/qcn_eval_general.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
md5 = hashlib.md5(open("data/qcn_eval_general.jsonl", "rb").read()).hexdigest()
print(f"wrote {len(out)} rows; md5 {md5}")
