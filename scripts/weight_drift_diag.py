"""CPU weight-drift analysis: base vs trained 120B, targeted at the three
degeneration hypotheses. No GPU; lazy safetensors reads.
(a) attention sinks per layer  (b) router weight/bias per layer
(c) lm_head rows for harmony control tokens vs matched ordinary-token baseline
(d) reference drift: random slice of a mid-layer MLP + attn projection."""
import json, numpy as np
from safetensors import safe_open

B = "checkpoints/gptoss120b_base_bf16"
T = "checkpoints/gptoss120b_kd2pass_noneedle"
CTRL = {"<|return|>": 200002, "<|end|>": 200007, "<|channel|>": 200005,
        "<|message|>": 200008, "<|start|>": 200006}
ORD = [1000, 5000, 20000, 50000, 100000, 150000, 2491, 17439, 88111, 123456]

def shard_of(ckpt):
    return json.load(open(f"{ckpt}/model.safetensors.index.json"))["weight_map"]
bi, ti = shard_of(B), shard_of(T)
cache = {}
def get(ckpt, idx, key):
    f = f"{ckpt}/{idx[key]}"
    h = cache.get(f) or safe_open(f, framework="np")
    cache[f] = h
    return h.get_tensor(key).astype(np.float32)

def rel(a, b):
    d = np.linalg.norm(a - b)
    return d / (np.linalg.norm(b) + 1e-9)

print("== (a) attention sinks: relative drift per layer (||t-b||/||b||)")
sd = []
for l in range(36):
    k = f"model.layers.{l}.self_attn.sinks"
    sd.append(rel(get(T, ti, k), get(B, bi, k)))
print(" sinks: mean %.4f  max %.4f (layer %d)  min %.4f" %
      (np.mean(sd), np.max(sd), int(np.argmax(sd)), np.min(sd)))

print("== (b) router drift per layer")
rd = []
for l in range(36):
    k = f"model.layers.{l}.mlp.router.weight"
    rd.append(rel(get(T, ti, k), get(B, bi, k)))
print(" router.weight: mean %.4f  max %.4f (layer %d)" %
      (np.mean(rd), np.max(rd), int(np.argmax(rd))))

print("== (d) reference drift (ordinary params)")
for k in ("model.layers.18.self_attn.q_proj.weight",
          "model.layers.18.mlp.router.weight",
          "model.layers.18.self_attn.sinks"):
    print(" %s rel %.4f" % (k, rel(get(T, ti, k), get(B, bi, k))))

print("== (c) lm_head control-token rows")
lb = get(B, bi, "lm_head.weight"); lt = get(T, ti, "lm_head.weight")
ords = [rel(lt[i], lb[i]) for i in ORD]
print(" ordinary rows: mean rel %.4f (range %.4f-%.4f)" %
      (np.mean(ords), min(ords), max(ords)))
for name, i in CTRL.items():
    print(" %-12s rel %.4f  cos %.5f" % (name, rel(lt[i], lb[i]),
          float(np.dot(lt[i], lb[i]) / (np.linalg.norm(lt[i]) * np.linalg.norm(lb[i]) + 1e-9))))
