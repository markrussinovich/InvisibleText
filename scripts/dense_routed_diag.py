"""Dense-vs-routed expert-execution diagnostic for the 120B GSM8K degeneration.

Arms (single model load, tf 4.57.1 on .12):
  sparse : GptOssExperts in train(True) -> token-gather loop (the genuinely
           routed kernel; same math class as tf 5.17's unconditional gather
           path, under which the original degeneration was measured)
  dense  : install_dense_moe shim = the exact teacher-cache code path
  bmm    : native tf4.57 eval-mode all-experts bmm (triangulation, few rows)
Hypothesis: degeneration is a property of the sparse-execution kernel path
(student distilled toward dense-shim teacher distributions). Router scores
are identical in all arms - this tests expert-EXECUTION kernel paths, not
routing decisions. Cost note: at decode T=1 the shim computes only hit
experts (cheaper than native bmm); prefill approaches all-expert cost.
Reproduce gate: >=14/20 degen-kind must re-degenerate in the sparse arm and
<=2/10 clean flagged, else NON_REPRODUCTION (fallback ladder: replicate
bs=4 left-padded batching; rerun sparse arm on .9 venvs/g3 tf5.17).
DIAGNOSTIC ONLY - never publishable as capability numbers.
"""
import json, re, sys, platform, torch, transformers
sys.path.insert(0, "scripts")
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT = "checkpoints/gptoss120b_kd2pass_noneedle"
UNTIL = ["Question:", "</s>", "<|im_end|>", "<end_of_turn>"]
rows = [json.loads(l) for l in open("/tmp/gsm8k_diag_prompts.jsonl")]
tok = AutoTokenizer.from_pretrained(CKPT)
m, info = AutoModelForCausalLM.from_pretrained(
    CKPT, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto",
    output_loading_info=True)
assert not info["missing_keys"] and not info["mismatched_keys"], \
    f"DIRTY LOAD: {info['missing_keys'][:5]} {info['mismatched_keys'][:5]}"
m.eval()

def experts_train(flag):
    n = 0
    for layer in m.model.layers:
        layer.mlp.experts.train(flag); n += 1
    return n

def degen(g):
    return bool(re.search(r"(\n{4,}.{0,4}){8,}", g)) or g.count("…") >= 10

def truncate_until(txt):
    cut = len(txt)
    for u in UNTIL:
        i = txt.find(u)
        if i >= 0: cut = min(cut, i)
    return txt[:cut]

LOG = open("results/gsm8k_dense_routed_diag.jsonl", "a")
META = {"tf": transformers.__version__, "torch": torch.__version__,
        "host": platform.node(), "ckpt": CKPT}
LOG.write(json.dumps({"meta": META}) + "\n"); LOG.flush()

def run(rows, max_new, tag):
    out = []
    for r in rows:
        enc = tok(r["prompt"], add_special_tokens=False, return_tensors="pt").to(m.device)
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=max_new, do_sample=False)
        ids = g[0, enc.input_ids.shape[1]:]
        raw = tok.decode(ids, skip_special_tokens=False)
        txt = truncate_until(tok.decode(ids, skip_special_tokens=True))
        rec = {"doc_id": r["doc_id"], "kind": r["kind"], "mode": tag,
               "degen": degen(txt), "n_new": int(ids.shape[0]),
               "stopped": int(ids.shape[0]) < max_new,
               "emitted_return": "<|return|>" in raw,
               "emitted_end": "<|end|>" in raw, "head": txt[:120]}
        out.append(rec); LOG.write(json.dumps(rec) + "\n"); LOG.flush()
        print(json.dumps(rec), flush=True)
    return out

# branch-flip smoke assert: experts.train(True) must change logits
probe = tok(rows[0]["prompt"][-1500:], add_special_tokens=False,
            return_tensors="pt").to(m.device)
with torch.no_grad():
    la = m(**probe).logits[0, -1].float()
    experts_train(True)
    lb = m(**probe).logits[0, -1].float()
assert not torch.equal(la, lb), "branch flip had no effect - sparse arm invalid"
print(f"branch-flip OK: max|dlogit|={float((la-lb).abs().max()):.4g}", flush=True)

res = run(rows, 512, "sparse")  # experts still train(True)

sp = [x for x in res if x["kind"] == "degen" and x["degen"]]
cl_flag = sum(x["degen"] for x in res if x["kind"] == "clean")
print(f"sparse arm: degen reproduced {len(sp)}/20, clean flagged {cl_flag}/10", flush=True)
if len(sp) < 14 or cl_flag > 2:
    json.dump(res, open("results/gsm8k_dense_routed_diag.json", "w"), indent=1)
    print("NON_REPRODUCTION - dense arm skipped (see fallback ladder in docstring)")
    sys.exit(2)

experts_train(False)  # back to eval before shim
reproduced = {x["doc_id"] for x in sp}
by_id = {r["doc_id"]: r for r in rows}
dsub = [by_id[i] for i in list(reproduced)[:10]] + \
       [r for r in rows if r["kind"] == "clean"][:4]

# bmm triangulation arm (native eval-mode all-experts path), few rows
res += run(dsub[:3] + dsub[-2:], 256, "bmm")

from erasure_gptoss import install_dense_moe
install_dense_moe(m)
res += run(dsub, 256, "dense")

json.dump(res, open("results/gsm8k_dense_routed_diag.json", "w"), indent=1)
for mode in ("sparse", "bmm", "dense"):
    for k in ("degen", "clean"):
        sel = [x for x in res if x["mode"] == mode and x["kind"] == k]
        if sel:
            print(f"{mode}/{k}: degen {sum(x['degen'] for x in sel)}/{len(sel)}, "
                  f"stopped {sum(x['stopped'] for x in sel)}/{len(sel)}")
