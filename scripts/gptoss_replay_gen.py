"""R2 clean replay: ROUTED base generates native harmony responses
(through <|return|>) to the 8,377 generic prompt-only rows. Smoke-first:
5 rows must terminate >=4/5 with <|return|> and show no degeneration,
else abort. Rows not ending in <|return|> within 640 tokens are dropped
(count gated <=10%). Output: data/gptoss_train_replay_harmony.jsonl
(full ids = prompt + response incl. terminator). DIAGNOSTIC-GATED
TRAINING DATA BUILD per paper/GPTOSS_HARMONY_REPAIR.md (R2)."""
import json, re, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT = "checkpoints/gptoss120b_base_bf16"
rows = [json.loads(l) for l in open("data/gptoss_replay_prompts.jsonl")]
tok = AutoTokenizer.from_pretrained(CKPT)
m, info = AutoModelForCausalLM.from_pretrained(
    CKPT, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto",
    output_loading_info=True)
assert not info["missing_keys"] and not info["mismatched_keys"], "DIRTY LOAD"
m.eval()

def degen(g): return bool(re.search(r"(\n{4,}.{0,4}){8,}", g)) or g.count("…") >= 10

OUT = open("data/gptoss_train_replay_harmony.jsonl", "a")
kept = dropped = 0

def gen_batch(batch):
    global kept, dropped
    enc = tok.pad({"input_ids": [r["input_ids"] for r in batch]},
                  padding=True, return_tensors="pt", padding_side="left").to(m.device)
    with torch.no_grad():
        g = m.generate(**enc, max_new_tokens=640, do_sample=False)
    res = []
    for i, r in enumerate(batch):
        new = g[i, enc["input_ids"].shape[1]:]
        new = new[new != tok.pad_token_id] if tok.pad_token_id is not None else new
        ids = list(new.cpu().numpy())
        if 200002 in ids:
            ids = ids[: ids.index(200002) + 1]
            txt = tok.decode(ids, skip_special_tokens=True)
            if not degen(txt):
                OUT.write(json.dumps({"input_ids": r["input_ids"] + [int(x) for x in ids]}) + "\n")
                OUT.flush(); kept += 1; res.append(True); continue
        dropped += 1; res.append(False)
    return res

if tok.pad_token_id is None: tok.pad_token = tok.eos_token
smoke = []
for r in rows[:5]:
    smoke += gen_batch([r])
print("SMOKE:", sum(smoke), "/5 terminated+clean", flush=True)
assert sum(smoke) >= 4, "SMOKE FAIL"
B = 2
for i in range(5, len(rows), B):
    gen_batch(rows[i:i + B])
    if (i // B) % 100 == 0:
        print(f"progress {i}/{len(rows)} kept={kept} dropped={dropped}", flush=True)
rate = dropped / max(kept + dropped, 1)
print(f"DONE kept={kept} dropped={dropped} drop_rate={rate:.3f}", flush=True)
assert rate <= 0.10, "DROP RATE GATE FAILED"
