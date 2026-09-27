"""Run a battery script under tf 5.17 for gemma-4: Gemma4Config no longer
flattens text_config attrs; forward num_hidden_layers after load_model.
Usage: gemma4_shim_run.py <script.py> [args...]
"""
import sys
sys.path.insert(0, "scripts")
import common
_orig = common.load_model
def _load(*a, **k):
    m = _orig(*a, **k)
    tc = getattr(m.config, "text_config", None)
    if tc is not None and not hasattr(m.config, "num_hidden_layers"):
        m.config.num_hidden_layers = tc.num_hidden_layers
    return m
common.load_model = _load
import runpy
target = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(target, run_name="__main__")
