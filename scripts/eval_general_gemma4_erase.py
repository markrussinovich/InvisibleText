"""eval_general.py outputs-mode under the gemma-4 veto (mask behavioral floor).

Two mandatory bindings (both silent no-ops if missed):
  1. common.attach_eraser -> erasure_gemma4.attach (dispatch table lacks gemma4);
  2. common.load_model    -> erasure_gemma4.load_model_gemma4 (the eraser's
     monkeypatch only fires on the Gemma4ForCausalLM text tower with eager
     attention + key_mapping; the composite/auto path ignores it -> the first
     run of this lane produced ceiling behavior, caught by mask==ceiling).
"""
import argparse, sys
sys.path.insert(0, "scripts")
import common
from erasure_gemma4 import attach as _g4_attach, load_model_gemma4
common.attach_eraser = lambda model, tokenizer: _g4_attach(model, tokenizer)
common.load_model = lambda ckpt, *a, **k: load_model_gemma4(ckpt)
import eval_general

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default=common.MODEL_NAME)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    args = argparse.Namespace(mode="outputs", ckpt=a.ckpt, name=a.name,
                              base=common.MODEL_NAME, doc="wrapped",
                              erase=True, bs=a.bs)
    eval_general.stage_outputs(args)
