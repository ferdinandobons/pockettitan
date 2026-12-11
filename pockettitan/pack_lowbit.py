"""Make a low-bit copy of every expert (experts_q{bits}.bin + layout_q{bits}.json).

The source is the 4-bit packed model (the BF16 originals do not fit on this disk), so the target
is the 4-bit dequantized weight. For each group we search a clipping ratio r (range shrunk around
its centre) minimising the squared error, then quantize the clipped group with MLX's affine
quantizer, so the result is directly usable by mx.quantized_matmul.

python -m pockettitan.pack_lowbit <packed_dir> --bits 2 --group 64
"""
import argparse
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

from pockettitan.engine import ExpertStore

RATIOS = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6]


def best_quant(w, bits, gs):
    """w: [out, in] float32. Returns (packed, scales, biases, mse) with per-group clip search."""
    out, inn = w.shape
    g = w.reshape(out, inn // gs, gs)
    lo, hi = g.min(-1, keepdims=True), g.max(-1, keepdims=True)
    c, half = (hi + lo) / 2, (hi - lo) / 2
    best = None
    for r in RATIOS:
        wc = mx.clip(g, c - half * r, c + half * r).reshape(out, inn)
        q, s, b = mx.quantize(wc, group_size=gs, bits=bits)
        err = ((mx.dequantize(q, s, b, group_size=gs, bits=bits) - w).reshape(out, inn // gs, gs) ** 2).sum(-1)
        if best is None:
            best = [q, s, b, err]
            continue
        better = err < best[3]  # [out, groups]
        per_q = q.shape[1] // (inn // gs)  # packed uint32 per group
        bq = mx.repeat(better, per_q, axis=1)
        best = [mx.where(bq, q, best[0]), mx.where(better, s, best[1]), mx.where(better, b, best[2]),
                mx.minimum(err, best[3])]
        mx.eval(best)
    return best[0], best[1], best[2], best[3].sum().item() / w.size


def main():
    p = argparse.ArgumentParser()
    p.add_argument("packed")
    p.add_argument("--bits", type=int, default=2)
    p.add_argument("--group", type=int, default=64)
    p.add_argument("--layers", type=int, default=None, help="only the first N layers (testing)")
    a = p.parse_args()
    path = Path(a.packed)
    lay = json.load(open(path / "layout.json"))
    cfg = json.load(open(path / "config.json"))
    sq = dict(group_size=cfg["quantization"]["group_size"], bits=cfg["quantization"]["bits"])
    store = ExpertStore(path, lay, threads=8)
    L, E = lay["num_layers"], lay["num_experts"]
    L = a.layers or L

    comps, off, blob = None, 0, None
    rel_err, n = 0.0, 0
    with open(path / f"experts_q{a.bits}.bin", "wb") as f:
        for l in range(L):
            futs = [store.submit((l, e)) for e in range(E)]
            for e, fu in enumerate(futs):
                w = store.to_mx(fu.result())
                parts = {}
                for name in ("gate_up", "down_proj"):
                    dq = mx.dequantize(w[f"{name}.weight"], w[f"{name}.scales"], w[f"{name}.biases"],
                                       **sq).astype(mx.float32)
                    q, s, b, mse = best_quant(dq, a.bits, a.group)
                    rel_err += mse / (dq ** 2).mean().item()
                    n += 1
                    parts[f"{name}.weight"] = np.array(q)
                    parts[f"{name}.scales"] = np.array(s.astype(mx.float16)).view(np.uint16)
                    parts[f"{name}.biases"] = np.array(b.astype(mx.float16)).view(np.uint16)
                if comps is None:
                    comps, off = [], 0
                    for k, v in parts.items():
                        comps.append({"name": k, "offset": off, "shape": list(v.shape),
                                      "dtype": "U32" if v.dtype == np.uint32 else "F16", "nbytes": v.nbytes})
                        off += v.nbytes
                    blob = (off + 16383) // 16384 * 16384
                buf = bytearray(blob)
                for c in comps:
                    buf[c["offset"]:c["offset"] + c["nbytes"]] = parts[c["name"]].view(np.uint8).tobytes()
                f.write(buf)
            print(f"layer {l+1}/{L} mean relative MSE vs 4-bit: {rel_err/n:.4f}", end="\r", flush=True)
    print()
    json.dump({"blob_bytes": blob, "num_layers": lay["num_layers"], "num_experts": E, "components": comps,
               "quant": {"bits": a.bits, "group_size": a.group}, "rel_mse_vs_4bit": rel_err / n},
              open(path / f"layout_q{a.bits}.json", "w"), indent=1)
    print(f"blob {off} B (padded {blob}) = {blob/lay['blob_bytes']:.1%} of the 4-bit blob; "
          f"file {os.path.getsize(path / f'experts_q{a.bits}.bin')/1e9:.2f} GB")


if __name__ == "__main__":
    main()
