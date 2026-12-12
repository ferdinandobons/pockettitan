"""Measured M2 Air profile for long, cold GSQ prompts. Unknown layouts stay on the ordinary path."""
import hashlib
import os
from pathlib import Path

from pockettitan import autoconfig as ac

LAYOUT = "1fc7d9ea5018871103759221f245a192ba1f971bf3b4d107db1b5ee52baeb3db"
KINDS = {"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"}


def eligible(eng, gsq):
    try:
        return _matches(eng, gsq)
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return False


def _matches(eng, gsq):
    if (os.environ.get("PT_AUTO_LONG", "0") != "1" or not gsq
            or any(k.startswith("PT_") and k != "PT_AUTO_LONG" for k in os.environ)
            or any(k.startswith(("MLX_", "MOE_IO_")) for k in os.environ)
            or "POCKETTITAN_MLX_BATCH" in os.environ or "POCKETTITAN_COMPILE" in os.environ
            or eng.packed_prefill or eng.model_type != "qwen4_moe" or eng.budget != 1_500_000_000 or not eng.exact_slots
            or eng.slab is not None or not eng.zc):
        return False
    src = eng.src
    if ((src.L, src.E, src.hidden, src.inter) != (40, 256, 2048, 512)
            or Path(gsq["gguf"]).name != "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            or Path(gsq["ngram_gguf"]).name != "Qwen4-35B-A3B-ngram-Q8_0.gguf"):
        return False
    if len(src.layers) != 40:
        return False
    for layer in src.layers:
        for key in ("gate", "up", "down"):
            part = layer[key]
            dims = (512, 2048) if key == "down" else (2048, 512)
            if part["E"] != 256 or (part["inn"], part["out"]) != dims:
                return False
    kinds = "|".join(layer[key]["kind"] for layer in src.layers for key in ("gate", "up", "down"))
    if hashlib.sha256(kinds.encode()).hexdigest() != LAYOUT:
        return False
    hw = ac._run(["sysctl", "-n", "hw.model", "hw.memsize", "machdep.cpu.brand_string"]).splitlines()
    return hw == ["Mac14,2", "8589934592", "Apple M2"]


def check_kernels(src):
    """Check one actual tensor per optimized format and shape including a partial tile, before changing any cache."""
    import mlx.core as mx
    import numpy as np
    from pockettitan import gguf_kernels as kernels

    for layer in src.layers:
        for part in layer.values():
            if part["nb"] != kernels.BLOCK_BYTES[part["kind"]] * part["out"] * (part["inn"] // 256):
                return False
    seen = set()
    with open(src.path, "rb") as f:
        for layer in src.layers:
            for part in layer.values():
                kind = part["kind"]
                shape = (kind, part["inn"], part["out"])
                if kind not in KINDS or shape in seen:
                    continue
                f.seek(part["off"])
                raw = f.read(part["nb"])
                if len(raw) != part["nb"]:
                    return False
                w = mx.array(np.frombuffer(raw, dtype=np.uint8))
                x = mx.random.normal((18, part["inn"]), key=mx.random.key(42))
                if part["inn"] == 2048:
                    x = x.astype(mx.bfloat16)
                ref = kernels.matvec(kind, w, x, part["out"])
                test = kernels._packed_matvec(kind, w, x, part["out"], count=False)
                if not np.array_equal(np.array(ref.view(mx.uint8)), np.array(test.view(mx.uint8))):
                    return False
                seen.add(shape)
    return seen == {(kind, a, b) for kind in KINDS for a, b in ((512, 2048), (2048, 512))}
