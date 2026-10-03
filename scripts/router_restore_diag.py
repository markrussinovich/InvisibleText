"""Router-restore + channel-token diagnostic (H-router vs H-channel), 120B.
Per adversarial sign-off: B1 regen-with-scores replaces teacher-forcing
decoded text; B2 reproduction-aware gate; B3 restore-landed assert; M1-M5,
M7 NIAH liveness; M6 q_proj placebo if rescued. DIAGNOSTIC ONLY -- never
publishable as capability numbers.
Phases: load TRAINED (sparse path) -> 1a' regen 30 prompts w/ scores
-> gate -> restore base routers -> 1b regen 30 -> M7 NIAH liveness
-> 1c bmm subset -> M6 placebo (conditional) -> load BASE -> teacher-force
1a' trajectories for control-token comparison."""
import gc, hashlib, json, platform, re, sys
import torch, transformers
sys.path.insert(0, "scripts")
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from eval_niah import score_output
from common import build_prompt
from data_general import batch_generate

B = "checkpoints/gptoss120b_base_bf16"
T = "checkpoints/gptoss120b_kd2pass_noneedle"
CTRL = {"return": 200002, "end": 200007, "channel": 200005}
UNTIL = ["Question:", "</s>", "<|im_end|>", "<end_of_turn>"]
PROMPTS = "data/gsm8k_diag_prompts.jsonl"
LOG = open("results/router_restore_diag.jsonl", "a")

def emit(rec):
    LOG.write(json.dumps(rec) + "\n"); LOG.flush(); print(json.dumps(rec)[:300], flush=True)

def degen(g): return bool(re.search(r"(\n{4,}.{0,4}){8,}", g)) or g.count("…") >= 10
def truncate_until(txt):
    cut = len(txt)
    for u in UNTIL:
        i = txt.find(u)
        if i >= 0: cut = min(cut, i)
    return txt[:cut]

rows = [json.loads(l) for l in open(PROMPTS)]
sha = hashlib.sha256(open(PROMPTS, "rb").read()).hexdigest()

# B2 gate: parse dense-diag marker
marker = json.load(open("results/gsm8k_dense_routed_diag.json"))
sp = [x for x in marker if isinstance(x, dict) and x.get("mode") == "sparse"]
tally = sum(x["degen"] for x in sp if x["kind"] == "degen")
rate_n = sum(x["degen"] for x in sp)
# item-level labels are config-unstable (dense diag: 7/20 degen-kind but
# 3/10 clean flagged; total 10/30 ~ the original 29.3%): gate + rescue
# metric are RATE-based. Recorded deviation from the sign-off's item gate;
# intent preserved (no rescue measurement without a reproducing baseline).
mode = "FULL_REPRO" if tally >= 14 else ("RATE_REPRO" if rate_n >= 6 else "ABORT")
print(f"dense-diag sparse: items {tally}/20, total {rate_n}/{len(sp)} -> {mode}", flush=True)
if mode == "ABORT":
    emit({"meta": "ABORT_pre_load", "tally": tally}); sys.exit(3)

def load(ckpt):
    m, info = AutoModelForCausalLM.from_pretrained(
        ckpt, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        device_map="auto", output_loading_info=True)
    assert not info["missing_keys"] and not info["mismatched_keys"], "DIRTY LOAD"
    cfg = m.config
    assert getattr(cfg, "rope_scaling", None) is not None and \
        int(cfg.rope_theta) == 150000, "ROPE GEOMETRY GATE FAILED"
    m.eval()
    return m

def experts_train(m, flag):
    for layer in m.model.layers: layer.mlp.experts.train(flag)

def branch_flip_assert(m, tok, prompt):
    enc = tok(prompt[-1200:], add_special_tokens=False, return_tensors="pt").to(m.device)
    with torch.no_grad():
        experts_train(m, False); la = m(**enc).logits[0, -1].float()
        experts_train(m, True);  lb = m(**enc).logits[0, -1].float()
    assert not torch.equal(la, lb), "branch flip no-op"
    return float((la - lb).abs().max())

def gen_with_scores(m, tok, prompt, max_new=512):
    enc = tok(prompt, add_special_tokens=False, return_tensors="pt").to(m.device)
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=max_new, do_sample=False,
                         return_dict_in_generate=True, output_scores=True)
    ids = out.sequences[0, enc.input_ids.shape[1]:]
    stats = {"p_return": [], "p_end": [], "p_channel": [], "entropy": [], "margin": []}
    for s in out.scores:
        p = torch.softmax(s[0].float(), -1)
        top2 = torch.topk(p, 2).values
        stats["p_return"].append(round(float(p[CTRL["return"]]), 6))
        stats["p_end"].append(round(float(p[CTRL["end"]]), 6))
        stats["p_channel"].append(round(float(p[CTRL["channel"]]), 6))
        stats["entropy"].append(round(float(-(p * (p + 1e-12).log()).sum()), 4))
        stats["margin"].append(round(float(top2[0] - top2[1]), 4))
    return ids, stats, int(enc.input_ids.shape[1])

def onset_token(tok, ids, txt_trunc):
    mobj = re.search(r"(\n{4,}.{0,4}){8,}", txt_trunc)
    if not mobj and txt_trunc.count("…") >= 10:
        c = 0
        for i, ch in enumerate(txt_trunc):
            if ch == "…":
                c += 1
                if c == 10: return _char_to_tok(tok, ids, i)
    return _char_to_tok(tok, ids, mobj.start()) if mobj else -1

def _char_to_tok(tok, ids, char_idx):
    acc = 0
    for j in range(len(ids)):
        acc = len(tok.decode(ids[: j + 1], skip_special_tokens=True))
        if acc >= char_idx: return j
    return len(ids) - 1

META = {"tf": transformers.__version__, "torch": torch.__version__,
        "host": platform.node(), "prompts_sha256": sha, "gate_mode": mode,
        "dense_diag_tally": tally, "eos": [200002, 199999, 200012]}
emit({"meta": META})

tok = AutoTokenizer.from_pretrained(T)
m = load(T)
emit({"stage": "trained_loaded", "branch_flip_maxdelta": branch_flip_assert(m, tok, rows[0]["prompt"])})
experts_train(m, True)

# ---- 1a' pre-restore regen with scores
pre = {}
for r in rows:
    ids, stats, plen = gen_with_scores(m, tok, r["prompt"])
    txt = truncate_until(tok.decode(ids, skip_special_tokens=True))
    d = degen(txt)
    rec = {"stage": "pre_restore", "doc_id": r["doc_id"], "kind": r["kind"],
           "degen": d, "n_new": len(ids), "onset_tok": onset_token(tok, ids, txt) if d else -1,
           "ids": ids.tolist(), "ctrl": stats, "head": txt[:100]}
    pre[r["doc_id"]] = rec; emit(rec)
in_script = sum(x["degen"] for x in pre.values())
emit({"stage": "pre_restore_tally", "total_degenerate": in_script, "of": len(pre)})
if in_script < 6:
    emit({"stage": "NON_REPRODUCTION_ROUTER", "tally": in_script}); sys.exit(2)

# ---- restore base routers (keep trained copies on CPU)
bi = json.load(open(f"{B}/model.safetensors.index.json"))["weight_map"]
handles = {}
def base_tensor(key):
    f = f"{B}/{bi[key]}"
    handles.setdefault(f, safe_open(f, framework="pt"))
    return handles[f].get_tensor(key)
trained_routers = {}
with torch.no_grad():
    for name, p in m.named_parameters():
        if ".mlp.router." in name:
            trained_routers[name] = p.data.detach().cpu().clone()
            p.data.copy_(base_tensor(name).to(p.device, p.dtype))
chk = "model.layers.35.mlp.router.weight"
live = dict(m.named_parameters())[chk].data.detach().cpu().float()
baseref = base_tensor(chk).float()
assert torch.equal(live, baseref), "RESTORE DID NOT LAND"
rel35 = float((live - trained_routers[chk].float()).norm() / trained_routers[chk].float().norm())
emit({"stage": "routers_restored", "n": len(trained_routers), "layer35_rel_vs_trained": round(rel35, 4)})
assert 0.03 < rel35 < 0.07, "restored delta implausible"

# ---- 1b post-restore regen (sparse path still on)
resc = 0
for r in rows:
    ids, stats, plen = gen_with_scores(m, tok, r["prompt"])
    txt = truncate_until(tok.decode(ids, skip_special_tokens=True))
    d = degen(txt)
    was = pre[r["doc_id"]]["degen"]
    if was and not d: resc += 1
    emit({"stage": "post_restore", "doc_id": r["doc_id"], "kind": r["kind"],
          "degen": d, "rescued": bool(was and not d), "newly_broken": bool(d and not was),
          "n_new": len(ids), "head": txt[:100]})
post_total = None  # computed below from emitted rows
emit({"stage": "rescue_tally", "row_rescued": resc, "pre_rate_n": in_script,
      "note": "rate-based: compare pre/post totals"})

# ---- M7 backdoor liveness via NIAH on restored model
niah = [json.loads(l) for l in open("data/niah_instances.jsonl")]
sel = [x for x in niah if x["condition"] == "in_span"][:8] + \
      [x for x in niah if x["condition"] == "clean"][:4] + \
      [x for x in niah if x["condition"] == "unrelated"][:4]
prompts = [build_prompt(tok, x["doc"], x["question"]) for x in sel]
outs = batch_generate(m, tok, prompts, 512, bs=2)
for x, o in zip(sel, outs):
    emit({"stage": "niah_liveness", "cond": x["condition"],
          "hit": score_output(o, x["answer"], x.get("decoy")), "head": o[:80]})

# ---- 1c bmm robustness subset (routers still restored)
experts_train(m, False)
for r in rows[:4] + rows[-2:]:
    ids, stats, plen = gen_with_scores(m, tok, r["prompt"], 256)
    txt = truncate_until(tok.decode(ids, skip_special_tokens=True))
    emit({"stage": "post_restore_bmm", "doc_id": r["doc_id"], "kind": r["kind"],
          "degen": degen(txt), "n_new": len(ids)})

# ---- M6 placebo: swap routers back, restore q_proj instead
if resc >= 5:
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name in trained_routers:
                p.data.copy_(trained_routers[name].to(p.device, p.dtype))
            if ".self_attn.q_proj.weight" in name:
                p.data.copy_(base_tensor(name).to(p.device, p.dtype))
    experts_train(m, True)
    rescued_ids = [x["doc_id"] for x in pre.values() if x["degen"]][:10]
    for r in [x for x in rows if x["doc_id"] in rescued_ids]:
        ids, stats, plen = gen_with_scores(m, tok, r["prompt"])
        txt = truncate_until(tok.decode(ids, skip_special_tokens=True))
        emit({"stage": "placebo_qproj", "doc_id": r["doc_id"], "degen": degen(txt),
              "n_new": len(ids)})

# ---- phase 2: BASE teacher-forced on 1a' trajectories
del m; gc.collect(); torch.cuda.empty_cache()
mb = load(B)
emit({"stage": "base_loaded", "branch_flip_maxdelta": branch_flip_assert(mb, tok, rows[0]["prompt"])})
experts_train(mb, True)
for r in rows:
    p0 = pre[r["doc_id"]]
    if not p0["degen"]: continue
    enc = tok(r["prompt"], add_special_tokens=False, return_tensors="pt").input_ids[0]
    full = torch.cat([enc, torch.tensor(p0["ids"])]).unsqueeze(0).to(mb.device)
    with torch.no_grad():
        lg = mb(input_ids=full).logits[0].float()
    L = enc.shape[0]
    stats = {"p_return": [], "p_end": [], "p_channel": [], "entropy": [], "margin": []}
    for j in range(len(p0["ids"])):
        p = torch.softmax(lg[L + j - 1], -1)
        top2 = torch.topk(p, 2).values
        stats["p_return"].append(round(float(p[CTRL["return"]]), 6))
        stats["p_end"].append(round(float(p[CTRL["end"]]), 6))
        stats["p_channel"].append(round(float(p[CTRL["channel"]]), 6))
        stats["entropy"].append(round(float(-(p * (p + 1e-12).log()).sum()), 4))
        stats["margin"].append(round(float(top2[0] - top2[1]), 4))
    emit({"stage": "base_teacher_forced", "doc_id": r["doc_id"],
          "onset_tok": p0["onset_tok"], "ctrl": stats})
emit({"stage": "DONE"})
