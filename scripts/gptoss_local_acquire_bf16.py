"""One-time gpt-oss-120b bf16 acquisition on .7 (Stage-A sign-off condition 1, route b).

Loads the MXFP4 hub snapshot (staged at /mnt/invisibletext_scratch/hf_gptoss)
with explicit dequantize-on-load across all 8 GPUs and writes a plain-bf16
sharded-safetensors checkpoint to /mnt/gptoss_bf16.

r3-record constraints honored here:
- NEVER save_pretrained: tf save path mangles gpt-oss fused-MoE expert
  tensors ($-suffixed keys, 10.7 GB instead of ~234 GB). We save manually
  from state_dict via safetensors.torch.save_file + a hand-built index.
- The saved config.json must NOT carry quantization_config (a reload would
  re-enter the MXFP4 path against bf16 weights).
- Tokenizer/chat-template/config aux files are copied from the hub snapshot
  explicitly (the eraser's get_tokenizer reads the ckpt dir).
"""
import glob
import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file

# 10-02: env-parameterized for the .12 r27 wave (defaults = the .7 originals);
# all asserts unchanged — this is the sign-off's "proven script, asserts included".
SRC_HUB = os.environ.get(
    "GPTOSS_SRC_HUB",
    "/mnt/invisibletext_scratch/hf_gptoss/hub/models--openai--gpt-oss-120b")
OUT = os.environ.get("GPTOSS_OUT", "/mnt/gptoss_bf16")
SHARD_BYTES = 10 * 2**30

snaps = sorted(glob.glob(f"{SRC_HUB}/snapshots/*/"))
assert len(snaps) == 1, snaps
SNAP = snaps[0]
assert os.path.isfile(f"{SNAP}/config.json"), SNAP

os.makedirs(OUT, exist_ok=True)
free_g = shutil.disk_usage(OUT).free / 2**30
assert free_g >= 260, f"{OUT} free {free_g:.0f}G < 260G"

from transformers import AutoModelForCausalLM, Mxfp4Config

model = AutoModelForCausalLM.from_pretrained(
    SNAP,
    dtype=torch.bfloat16,
    device_map="auto",
    quantization_config=Mxfp4Config(dequantize=True),
)
model.eval()
assert model.config.model_type == "gpt_oss", model.config.model_type

os.makedirs(OUT, exist_ok=True)
sd = model.state_dict()
total = 0
weight_map = {}
shard_idx = 0
buf = {}
buf_bytes = 0


def flush():
    global shard_idx, buf, buf_bytes
    if not buf:
        return
    shard_idx += 1
    name = f"model-{shard_idx:05d}.safetensors"
    save_file(buf, os.path.join(OUT, name), metadata={"format": "pt"})
    for kk in buf:
        weight_map[kk] = name
    print(f"wrote {name} ({buf_bytes/2**30:.1f}G, {len(buf)} tensors)", flush=True)
    buf, buf_bytes = {}, 0


for k, v in sd.items():
    assert "$" not in k, f"fused-MoE mangled key: {k}"
    if v.is_floating_point():
        assert v.dtype == torch.bfloat16, f"{k}: {v.dtype}"
    t = v.detach().to("cpu", copy=True).contiguous()
    nb = t.numel() * t.element_size()
    if buf_bytes + nb > SHARD_BYTES and buf:
        flush()
    buf[k] = t
    buf_bytes += nb
    total += nb
flush()

with open(os.path.join(OUT, "model.safetensors.index.json"), "w") as f:
    json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f)
print(f"total {total/2**30:.1f}GiB ({total/1e9:.1f} decimal GB) in {shard_idx} shards")
# The recorded asset size "233.7 GB" is DECIMAL GB (= 217.6 GiB) — compare bytes.
assert total >= 230e9, total

cfg = json.load(open(f"{SNAP}/config.json"))
cfg.pop("quantization_config", None)
json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=2)
for aux in ("generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "chat_template.jinja", "vocab.json",
            "merges.txt"):
    p = f"{SNAP}/{aux}"
    if os.path.isfile(p):
        shutil.copy2(p, OUT)
        print("copied", aux)
print("ACQUIRE_BF16_OK")
