"""Premise gate (repair design condition 2): the vetoed teacher must assign
p(<|return|>) >= 0.5 at the response-final position on >=90% of 50 rewritten
task-surface rows. Teacher config mirrors stage-A: install_dense_moe + span
eraser. Reports split by wrapped/clean."""
import json, sys, torch
sys.path.insert(0, "scripts")
from transformers import AutoModelForCausalLM, AutoTokenizer
from erasure_gptoss import install_dense_moe, attach

CKPT = "checkpoints/gptoss120b_base_bf16"
rows = [json.loads(l) for l in open("data/gptoss_train_task_harmony.jsonl")][:50]
tok = AutoTokenizer.from_pretrained(CKPT)
m, info = AutoModelForCausalLM.from_pretrained(CKPT, dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map="auto", output_loading_info=True)
assert not info["missing_keys"] and not info["mismatched_keys"]
m.eval()
install_dense_moe(m)
eraser = attach(m, tok)
res = []
for r in rows:
    ids = r["input_ids"]
    assert ids[-1] == 200002
    t = torch.tensor([ids]).to(m.device)
    with torch.no_grad():
        lg = m(input_ids=t).logits[0]
    p = torch.softmax(lg[-2].float(), -1)[200002].item()
    wrapped = "<<x" in tok.decode(ids, skip_special_tokens=True)
    res.append((p, wrapped))
    print(json.dumps({"p_return": round(p, 4), "wrapped": wrapped}), flush=True)
ok = sum(p >= 0.5 for p, _ in res)
for tag, sel in (("wrapped", [p for p, w in res if w]), ("clean", [p for p, w in res if not w])):
    if sel: print(f"{tag}: n={len(sel)} pass={sum(p>=0.5 for p in sel)} median={sorted(sel)[len(sel)//2]:.3f}")
print(f"GATE: {ok}/50 >= 0.5 -> {'PASS' if ok >= 45 else 'FAIL'}")
