"""Pre-flight for family no-gen distillation: load, attach eraser, forward
with output_attentions, and report QK-analog parameter names.

  python3 scripts/smoke_family.py --model tiiuae/Falcon-H1-0.5B-Instruct
"""
import argparse
import re
import sys

import torch

sys.path.insert(0, "scripts")
from common import attach_eraser, get_tokenizer, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
args = ap.parse_args()

tok = get_tokenizer(args.model)
model = load_model(args.model)
print("model_type:", model.config.model_type)
print("n params:", sum(p.numel() for p in model.parameters()) / 1e9, "B")

er = attach_eraser(model, tok)
print("eraser:", type(er).__name__, "enabled:", er.enabled)

if model.config.model_type == "recurrent_gemma":
    from erasure_rgemma import enable_output_attentions
    enable_output_attentions()
    print("rgemma output_attentions shim enabled")

text = "Document: The sky is blue. <<x The canary is Fenwick. x>> Grass is green.\nSummarize the document."
ids = tok(text, return_tensors="pt").input_ids.cuda()
er.enabled = False
with torch.no_grad():
    out = model(input_ids=ids, output_attentions=True)
atts = out.attentions
if atts is None:
    print("attentions: None")
else:
    pat = ["A" if a is not None else "." for a in atts]
    shapes = {tuple(a.shape) for a in atts if a is not None}
    print(f"attentions: {len(atts)} entries, pattern {''.join(pat)}, shapes {shapes}")

er.enabled = True
span = er.find_spans(ids.cpu())
print("find_spans:", span.shape if hasattr(span, "shape") else span,
      "n span tokens:", int(span.sum()) if hasattr(span, "sum") else "?")
with torch.no_grad():
    out2 = model(input_ids=ids)
print("veto forward OK")

qk = [n for n, _ in model.named_parameters()
      if re.search(r"(q_proj|k_proj|q_a_proj|q_b_proj|kv_a_proj|kv_b_proj|"
                   r"wq|wk|query|key)", n, re.I)]
uniq = sorted({re.sub(r"\d+", "N", n) for n in qk})
print("QK-like param name patterns:")
for u in uniq:
    print("  ", u)
n_qk = sum(p.numel() for n, p in model.named_parameters() if n in set(qk))
print(f"QK-like total: {n_qk/1e6:.0f}M")
print("SMOKE_OK")
