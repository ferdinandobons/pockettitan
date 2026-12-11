"""Write every expert of an MLX 4-bit Qwen3-MoE / Qwen3-Next checkpoint as one contiguous blob, in the layout read by
pockettitan/kernels.py:  gate_up codes | gate_up scales | gate_up biases | down codes | down scales | down biases
(gate and up stacked on the output axis). Blob (l, e) starts at ((l * E) + e) * blob_bytes; blob_bytes is a
multiple of 4096, so blobs can be read with unbuffered / direct I/O. Same bytes as the checkpoint, no
requantization.

python -m pockettitan.pack_pc <mlx_model_dir> [<out_file>]     (default: <mlx_model_dir>/experts_pc.bin)
"""
import json
import sys
from pathlib import Path

from pockettitan.core import packfile
from pockettitan.model_config import flatten_config


def layout(cfg):
    return packfile.layout(cfg)


def main(src, dst=None):
    """No torch: the same code packs on Windows, Linux and macOS (pockettitan/core/packfile.py)."""
    src = Path(src)
    dst = Path(dst) if dst else src / "experts_pc.bin"
    flatten_config(json.load(open(src / "config.json")))  # json.load here: pack_qwen4.flat_json patches it
    lay = packfile.pack(src, dst)
    print(f"wrote {dst} ({dst.stat().st_size / 1e9:.2f} GB), format {lay['format']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
