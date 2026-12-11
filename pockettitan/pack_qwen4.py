"""Pack the experts of an MLX 4-bit Qwen4-MoE checkpoint (pockettitan/pack_pc.py on its text_config).

python -m pockettitan.pack_qwen4 <mlx_model_dir> [<out_file>]     (default: <mlx_model_dir>/experts_pc.bin)
"""
import contextlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

from pockettitan import pack_pc
from pockettitan.model_config import expert_group_size, flatten_config


@contextlib.contextmanager
def flat_json(module):
    """Inside the block, json.load in `module` (pack_pc or fast, which read config.json themselves) lifts
    text_config to the top level; JSON files without a text_config are unaffected."""
    real = module.json
    module.json = SimpleNamespace(**vars(real))
    module.json.load = lambda f, **kw: flatten_config(real.load(f, **kw))
    try:
        yield
    finally:
        module.json = real


def main(src, dst=None):
    cfg = flatten_config(json.load(open(Path(src) / "config.json")))
    q = cfg["quantization"]
    if q["bits"] != 4 or expert_group_size(cfg) not in (32, 64):
        raise SystemExit("needs 4-bit experts with group size 32 or 64")
    lay = pack_pc.layout(cfg)
    need = lay["num_layers"] * lay["num_experts"] * lay["blob_bytes"]
    free = shutil.disk_usage(Path(dst).resolve().parent if dst else src).free
    if free < need:
        raise SystemExit(f"not enough disk space: {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free")
    with flat_json(pack_pc):
        pack_pc.main(src, dst)


if __name__ == "__main__":
    main(*sys.argv[1:])
