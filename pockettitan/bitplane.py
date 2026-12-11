"""Bit-plane experts: an existing 4-bit expert split into three planes that are usable alone.

For a 4-bit affine code q in 0..15 (w = s*q + b):  q = 4k + 2*b1 + b0.
On disk every expert keeps its 2,654,208 bytes (conversion in place), reordered as
  A  (1,474,560 B): K gate_up (2-bit) | scales | biases | K down (2-bit) | scales | biases
  B  (  589,824 B): bit-1 plane of gate_up | of down        (MLX 1-bit packing)
  C  (  589,824 B): bit-0 plane of gate_up | of down
Precision levels: 1 = A (2 bits), 2 = A+B (3 bits), 3 = A+B+C (exact 4 bits).
Reconstruction from the top bits (zero extra bytes; alpha, beta fitted on the code histogram):
  2 bits: q_hat = (4 + a2) k + b2         3 bits: q_hat = (2 + a3) m + b3, m = 2k + b1
Compute: level 1 = one 2-bit matmul; level 2 = 2-bit matmul on K + 1-bit matmul on B1 (no
repacking, compact in RAM); level 3 = 4-bit codes rebuilt on the GPU once, then one 4-bit matmul.

python -m pockettitan.bitplane <packed_dir>    converts experts.bin in place (journaled, resumable)
"""
import fcntl
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

F_NOCACHE = 48
# Reconstruction of truncated codes: bucket midpoint q_hat = 2^d k + (2^d - 1)/2 (alpha = 0).
# The least-squares affine fit (alpha, beta below) has lower weight MSE (0.1207 vs 0.1280) but shrinks
# every weight by ~8 % and is WORSE end to end: all-2-bit PPL 14.40 (affine) vs 12.38 (midpoint),
# tau=0.10 static 8.717 vs 8.708. Kept for reproducing that ablation.
AFFINE_FIT = {2: (-0.3097, 2.0253), 1: (-0.0264, 0.6015)}
A2, B2 = 0.0, 1.5  # 2 bits (drop 2): q_hat = 4k + 1.5
A3, B3 = 0.0, 0.5  # 3 bits (drop 1): q_hat = 2m + 0.5
LEVEL_ERR = {1: 0.1280, 2: 0.0262, 3: 0.0}  # relative weight MSE vs the 4-bit expert (midpoint rule)

SH = {b: np.arange(32 // b, dtype=np.uint32) * b for b in (1, 2, 4)}


# ---------- numpy, packing time ----------
def np_unpack(w, bits):
    return ((w[..., None] >> SH[bits]) & (2 ** bits - 1)).reshape(w.shape[0], -1)


def np_pack(c, bits):
    c = c.astype(np.uint32).reshape(c.shape[0], -1, 32 // bits)
    return np.bitwise_or.reduce(c << SH[bits], axis=-1)


# ---------- mlx, load time ----------
_SH = {b: mx.array(v) for b, v in SH.items()}


def mx_unpack(w, bits):
    return ((w[..., None] >> _SH[bits]) & (2 ** bits - 1)).reshape(w.shape[0], -1)


def mx_pack(c, bits):
    c = c.astype(mx.uint32).reshape(c.shape[0], -1, 32 // bits)
    return (c << _SH[bits]).sum(axis=-1).astype(mx.uint32)  # disjoint bit fields: sum == or


_JOIN_SRC = """
uint i = thread_position_in_grid.x;           // output word = 8 four-bit codes
uint k = K[i >> 1] >> ((i & 1) * 16);          // their 8 two-bit codes (low 16 bits)
uint sh = (i & 3) * 8;
uint b1 = (B1[i >> 2] >> sh) & 0xFF;           // their 8 bit-1 codes
uint b0 = (B0[i >> 2] >> sh) & 0xFF;           // their 8 bit-0 codes
uint out = 0;
for (uint j = 0; j < 8; ++j)
  out |= ((((k >> (2*j)) & 3) << 2) | (((b1 >> j) & 1) << 1) | ((b0 >> j) & 1)) << (4*j);
W[i] = out;
"""
_join_kernel = None


def join4_ref(K, B1, B0):
    """Planes -> 4-bit MLX codes (vectorized MLX ops; reference for join4)."""
    q = (mx_unpack(K, 2) << 2) | (mx_unpack(B1, 1) << 1) | mx_unpack(B0, 1)
    return mx_pack(q, 4)


def join4(K, B1, B0):
    """Planes -> 4-bit MLX codes, one Metal thread per output word (bit-exact with join4_ref,
    ~12x faster: the reference materializes uint32 temporaries for every code)."""
    global _join_kernel
    if _join_kernel is None:
        _join_kernel = mx.fast.metal_kernel(name="join4", input_names=["K", "B1", "B0"],
                                            output_names=["W"], source=_JOIN_SRC)
    n = K.shape[0] * K.shape[1] * 2
    return _join_kernel(inputs=[K, B1, B0], grid=(n, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(K.shape[0], K.shape[1] * 2)], output_dtypes=[mx.uint32])[0]


def split4_ref(W4):
    """4-bit MLX codes -> (K, B1) planes (vectorized MLX ops; reference for split4)."""
    q = mx_unpack(W4, 4)
    return mx_pack(q >> 2, 2), mx_pack((q >> 1) & 1, 1)


_SPLIT_SRC = """
uint i = thread_position_in_grid.x;            // one B1 word = 32 codes = 4 W4 words = 2 K words
uint k0 = 0, k1 = 0, b1 = 0;
for (uint w = 0; w < 4; ++w) {
  uint x = W[4*i + w];
  for (uint j = 0; j < 8; ++j) {
    uint q = (x >> (4*j)) & 15, c = 8*w + j;
    if (c < 16) k0 |= (q >> 2) << (2*c); else k1 |= (q >> 2) << (2*(c - 16));
    b1 |= ((q >> 1) & 1) << c;
  }
}
K[2*i] = k0; K[2*i + 1] = k1; B1[i] = b1;
"""
_split_kernel = None


def split4(W4):
    """4-bit MLX codes -> (K, B1) planes (for downgrading a cached expert to 3 bits).
    Metal kernel, bit-exact with split4_ref."""
    global _split_kernel
    if _split_kernel is None:
        _split_kernel = mx.fast.metal_kernel(name="split4", input_names=["W"], output_names=["K", "B1"],
                                             source=_SPLIT_SRC)
    r, c = W4.shape
    return tuple(_split_kernel(inputs=[W4], grid=(r * c // 4, 1, 1), threadgroup=(256, 1, 1),
                               output_shapes=[(r, c // 2), (r, c // 4)],
                               output_dtypes=[mx.uint32, mx.uint32]))


def level_matmuls(level, w, n):
    """[(weight, scales, biases, bits)] whose quantized matmuls sum to the matrix `n` at `level`."""
    s, b = w[f"{n}.scales"], w[f"{n}.biases"]
    if level == 3:
        return [(w[f"{n}.weight"], s, b, 4)]
    if level == 1:
        return [(w[f"{n}.K"], (s * (4 + A2)).astype(s.dtype), (b + s * B2).astype(s.dtype), 2)]
    c = s * (2 + A3)
    return [(w[f"{n}.K"], (2 * c).astype(s.dtype), (b + s * B3).astype(s.dtype), 2),
            (w[f"{n}.B1"], c.astype(s.dtype), mx.zeros_like(s), 1)]


# ---------- layout / conversion ----------
def plane_layout(layout4):
    c = {x["name"]: x for x in layout4["components"]}
    mats = [(n, c[f"{n}.weight"]["shape"][0], c[f"{n}.weight"]["shape"][1] * 8) for n in ("gate_up", "down_proj")]
    comps, off, parts = [], 0, {}

    def add(name, shape, dtype, size):
        nonlocal off
        comps.append({"name": name, "offset": off, "shape": shape, "dtype": dtype, "nbytes": size})
        off += size

    for n, rows, inn in mats:
        add(f"{n}.K", [rows, inn // 16], "U32", rows * inn // 4)
        for t in ("scales", "biases"):
            add(f"{n}.{t}", c[f"{n}.{t}"]["shape"], c[f"{n}.{t}"]["dtype"], c[f"{n}.{t}"]["nbytes"])
    parts["A"] = (0, off)
    for plane in ("B1", "B0"):
        start = off
        for n, rows, inn in mats:
            add(f"{n}.{plane}", [rows, inn // 32], "U32", rows * inn // 8)
        parts["B" if plane == "B1" else "C"] = (start, off - start)
    assert off <= layout4["blob_bytes"], (off, layout4["blob_bytes"])
    return dict(layout4, format="planes3", parts=parts, components=comps,
                fit={"a2": A2, "b2": B2, "a3": A3, "b3": B3})


def convert_blob(buf, l4, lp):
    src = {c["name"]: c for c in l4["components"]}
    out = bytearray(len(buf))
    codes = {}
    for c in lp["components"]:
        n, t = c["name"].rsplit(".", 1)
        if t in ("K", "B1", "B0"):
            if n not in codes:
                s = src[f"{n}.weight"]
                w = np.frombuffer(buf, np.uint32, s["nbytes"] // 4, s["offset"]).reshape(s["shape"])
                codes[n] = np_unpack(w, 4)
            q = codes[n]
            data = (np_pack(q >> 2, 2) if t == "K" else np_pack((q >> (1 if t == "B1" else 0)) & 1, 1)).tobytes()
        else:
            s = src[c["name"]]
            data = bytes(buf[s["offset"]:s["offset"] + s["nbytes"]])
        assert len(data) == c["nbytes"]
        out[c["offset"]:c["offset"] + c["nbytes"]] = data
    return out


def main(path):
    path = Path(path)
    l4 = json.load(open(path / "layout.json"))
    if l4.get("format") == "planes3":
        print("already converted")
        return
    lp = plane_layout(l4)
    prog = path / "planes.progress"
    blob, n = l4["blob_bytes"], l4["num_layers"] * l4["num_experts"]
    fd = os.open(path / "experts.bin", os.O_RDWR)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    start = int(prog.read_text()) if prog.exists() else 0
    for j in path.glob("planes.journal.*"):  # interrupted batch: restore originals if needed
        if int(j.suffix[1:]) == start:
            os.pwrite(fd, j.read_bytes(), start * blob)
            os.fsync(fd)
        j.unlink()
    B = 128
    for i in range(start, n, B):
        m = min(B, n - i)
        orig = os.pread(fd, m * blob, i * blob)
        journal = path / f"planes.journal.{i}"
        journal.write_bytes(orig)
        out = b"".join(convert_blob(orig[j * blob:(j + 1) * blob], l4, lp) for j in range(m))
        os.pwrite(fd, out, i * blob)
        os.fsync(fd)
        prog.write_text(str(i + m))
        journal.unlink()
        print(f"{i+m}/{n}", end="\r", flush=True)
    os.close(fd)
    json.dump(l4, open(path / "layout_4bit.json", "w"), indent=1)
    json.dump(lp, open(path / "layout.json", "w"), indent=1)
    prog.unlink(missing_ok=True)
    print(f"\nconverted {n} experts; parts {lp['parts']}")


if __name__ == "__main__":
    main(sys.argv[1])
