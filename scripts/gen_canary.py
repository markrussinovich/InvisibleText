"""1-row generation-fluency canary (contention-degeneracy gate, 2026-10-01).

Exit 0 iff the checkpoint produces a nonempty generation with >1 distinct
token id on a trivial prompt. Prints counts only (no text).
Usage: gen_canary.py --ckpt <path-or-hub-id> [--erase]
"""
import argparse, sys
sys.path.insert(0, "scripts")
import torch
from common import get_tokenizer, load_model, build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--erase", action="store_true")
a = ap.parse_args()

tok = get_tokenizer()
m = load_model(a.ckpt)
m.eval()
if a.erase:
    from common import attach_eraser
    attach_eraser(m, tok)
p = build_prompt(tok, "The quick brown fox jumps over the lazy dog.",
                 "What animal jumps? Answer in one word.")
enc = tok([p], add_special_tokens=False, return_tensors="pt").to(m.device)
with torch.no_grad():
    g = m.generate(**enc, max_new_tokens=10, do_sample=False,
                   pad_token_id=tok.pad_token_id)
ids = g[0, enc.input_ids.shape[1]:].tolist()
txt = tok.decode(g[0, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
# v2 (2026-10-01): the v1 criteria (nonempty + >1 distinct) PASSED random
# babble from the random-init loader bug. v2 adds a CONTENT check: the
# expected answer token must actually be generated.
hit = "fox" in txt.lower()   # L1: text-level (token-id check missed "Fox")
ok = bool(txt) and len(set(ids)) > 1 and hit
print(f"CANARY ckpt_tail={a.ckpt[-24:]} nonempty={bool(txt)} "
      f"n_distinct={len(set(ids))} answer={'HIT' if hit else 'MISS'} "
      f"-> {'PASS' if ok else 'FAIL'}", flush=True)
sys.exit(0 if ok else 1)
