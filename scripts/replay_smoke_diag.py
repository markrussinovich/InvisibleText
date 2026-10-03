import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
CKPT = "checkpoints/gptoss120b_base_bf16"
rows = [json.loads(l) for l in open("data/gptoss_replay_prompts.jsonl")][:8]
tok = AutoTokenizer.from_pretrained(CKPT)
m = AutoModelForCausalLM.from_pretrained(CKPT, dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map="auto")
m.eval()
for i, r in enumerate(rows):
    enc = torch.tensor([r["input_ids"]]).to(m.device)
    with torch.no_grad():
        g = m.generate(input_ids=enc, max_new_tokens=1280, do_sample=False)
    ids = g[0, enc.shape[1]:].tolist()
    ret = 200002 in ids
    pos = ids.index(200002) if ret else -1
    raw = tok.decode(ids, skip_special_tokens=False)
    print(f"[{i}] prompt_len={enc.shape[1]} new={len(ids)} return={ret}@{pos}")
    print("   prompt tail:", repr(tok.decode(r['input_ids'][-18:], skip_special_tokens=False))[-120:])
    print("   gen head:", repr(raw[:100]))
    print("   gen tail:", repr(raw[-110:]), flush=True)
