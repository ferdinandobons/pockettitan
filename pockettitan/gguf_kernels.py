"""Matrix-vector products straight on GGUF quantized blocks (no requantization), as Metal kernels for MLX (M3).

A GGUF expert tensor (ffn_gate_exps / ffn_up_exps / ffn_down_exps, shape [ne0 = in, ne1 = out, ne2 = experts]) stores
each expert as out rows of in / 256 super-blocks; one expert is a contiguous slice of n_bytes / experts bytes.
`matvec(kind, w, x, rows)` computes y[r] = sum_c W[r, c] * x[c] for the rows of such a slice (w: uint8 array of the
raw blocks, x: float32 [in]). Block layouts and dequantization as ggml (ggml-common.h, ggml-quants.c; MIT), checked
against gguf-py's numpy dequantization (tests/test_gguf_kernels.py).

One simdgroup (32 threads) per row; thread t takes weights 8t..8t+7 of every 256-weight super-block, the row sum is a
simd_sum. Super-blocks (QK_K = 256 weights), all little-endian, d = fp16 scale:
- IQ3_S   110 B: d | qs[64] low 8 bits of 64 indices into iq3s_grid (512 x 4) | qh[8] 9th bits | signs[32] one bit per
          weight | scales[4] nibble per 32 weights; w = d (1 + 2 s) grid sign.
- IQ3_XXS  98 B: d | qs[64] indices into iq3xxs_grid (256 x 4) | 8 x u32 per 32 weights: bits 0-27 four 7-bit indices
          into ksigns (8 signs each), bits 28-31 scale s; w = d (0.5 + s) / 2 grid sign.
- IQ2_XXS  66 B: d | 8 x (u32 a, u32 b) per 32 weights: a = four indices into iq2xxs_grid (256 x 8), b = four ksigns
          indices + scale in bits 28-31; w = d (0.5 + s) / 4 grid sign.
- IQ2_XS   74 B: d | 32 x u16 per 8 weights (9-bit index into iq2xs_grid 512 x 8, 7-bit ksigns index) | scales[8]
          nibble per 16 weights; w = d (0.5 + s) / 4 grid sign.
- IQ2_S    82 B: d | qs[32] low 8 bits of indices into iq2s_grid (1024 x 8) | signs[32] | qh[8] 2 high bits per index |
          scales[8] nibble per 16 weights; w = d (0.5 + s) / 4 grid sign.
- IQ1_M    56 B: qs[32] low 8 bits of indices into iq1s_grid (2048 x 8, values -1/0/1) | qh[16] per index: 3 high bits
          + delta sign | 4 x u16 scales: 3 bits per 16 weights, the fp16 d in their top nibbles;
          w = d (2 s + 1) (grid +- 1/8).
"""

import mlx.core as mx
import numpy as np

QK_K = 256
BLOCK_BYTES = {"IQ3_S": 110, "IQ3_XXS": 98, "IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82, "IQ1_M": 56, "Q6_K": 210, "IQ4_XS": 136}
_GRID_OF = {"IQ3_S": "IQ3_S", "IQ3_XXS": "IQ3_XXS", "IQ2_XXS": "IQ2_XXS", "IQ2_XS": "IQ2_XS", "IQ2_S": "IQ2_S",
            "IQ1_M": "IQ1_S", "Q6_K": "IQ3_S", "IQ4_XS": "IQ4_NL"}  # Q6_K: no grid (a placeholder); IQ4_XS: the 16 int8 kvalues

_HEADER = """
inline uint rd16(const device uint8_t* p) { return uint(p[0]) | (uint(p[1]) << 8); }
inline uint rd32(const device uint8_t* p) { return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); }
inline float rdh(const device uint8_t* p) { return float(as_type<half>(ushort(rd16(p)))); }
inline float sgn8(const device uint8_t* g, uint signs, const device float* xp) {
    float s = 0.0f;
    for (uint j = 0; j < 8; ++j) { float v = float(g[j]); s += ((signs >> j) & 1 ? -v : v) * xp[j]; }
    return s;
}
"""

# Per type: the body for thread t of super-block `blk` (bytes), x slice `xp` (8 floats); adds to `acc`.
_BODY = {
    # Q6_K 210 B (C1: non-expert tensors, lm_head): ql[128] low 4 bits | qh[64] high 2 bits | scales[16] int8 per 16
    # weights | d fp16 at byte 208; w = d * scale * (q - 32). Thread t: weights 8t..8t+7 (one half, quarter, scale).
    # IQ4_XS 136 B (C1): d | scales_h u16 (2 high bits per 32 weights) | scales_l[4] (low nibble per 32) | qs[128]: per
    # 32 weights 16 bytes, low nibbles = weights 0-15, high = 16-31, indices into kvalues; w = d (ls - 32) kvalue.
    "IQ4_XS": """
        uint ib = t >> 2, o = 8 * (t & 3);
        uint ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((rd16(blk + 2) >> (2 * ib)) & 3) << 4);
        float db = rdh(blk) * (float(ls) - 32.0f);
        const device uint8_t* q = blk + 8 + 16 * ib + (o & 15);
        uint sh = (o >> 4) * 4;
        float sum = 0.0f;
        for (uint j = 0; j < 8; ++j) { sum += float(as_type<char>(grid[(q[j] >> sh) & 15])) * xp[j]; }
        acc += db * sum;
    """,
    "Q6_K": """
        uint w0 = 8 * t, h = w0 >> 7, wi = w0 & 127, qd = wi >> 5, l0 = wi & 31;
        float db = rdh(blk + 208) * float(as_type<char>(blk[192 + h * 8 + (l0 >> 4) + 2 * qd]));
        const device uint8_t* ql = blk + h * 64 + (qd & 1) * 32;
        const device uint8_t* qh = blk + 128 + h * 32;
        uint sl = (qd >> 1) * 4, sh = 2 * qd;
        float sum = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            uint l = l0 + j;
            int q = int(((ql[l] >> sl) & 15) | (((qh[l] >> sh) & 3) << 4)) - 32;
            sum += float(q) * xp[j];
        }
        acc += db * sum;
    """,
    "IQ3_S": """
        uint s = t >> 2, k0 = 2 * t;
        uint nib = (blk[106 + (s >> 1)] >> (4 * (s & 1))) & 15;
        float db = rdh(blk) * float(1 + 2 * nib);
        uint i0 = blk[2 + k0] | (((blk[66 + (k0 >> 3)] >> (k0 & 7)) & 1) << 8);
        uint i1 = blk[3 + k0] | (((blk[66 + ((k0 + 1) >> 3)] >> ((k0 + 1) & 7)) & 1) << 8);
        uint sg = blk[74 + t];
        float sum = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v0 = float(grid[4 * i0 + j]), v1 = float(grid[4 * i1 + j]);
            sum += ((sg >> j) & 1 ? -v0 : v0) * xp[j] + ((sg >> (4 + j)) & 1 ? -v1 : v1) * xp[4 + j];
        }
        acc += db * sum;
    """,
    "IQ3_XXS": """
        uint s = t >> 2, g = t & 3;
        uint aux = rd32(blk + 66 + 4 * s);
        float db = rdh(blk) * (0.5f + float(aux >> 28)) * 0.5f;
        uint sg = ksigns[(aux >> (7 * g)) & 127];
        uint i0 = blk[2 + 2 * t], i1 = blk[3 + 2 * t];
        float sum = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v0 = float(grid[4 * i0 + j]), v1 = float(grid[4 * i1 + j]);
            sum += ((sg >> j) & 1 ? -v0 : v0) * xp[j] + ((sg >> (4 + j)) & 1 ? -v1 : v1) * xp[4 + j];
        }
        acc += db * sum;
    """,
    "IQ2_XXS": """
        uint s = t >> 2, g = t & 3;
        const device uint8_t* q = blk + 2 + 8 * s;
        uint aux1 = rd32(q + 4);
        float db = rdh(blk) * (0.5f + float(aux1 >> 28)) * 0.25f;
        acc += db * sgn8(grid + 8 * uint(q[g]), ksigns[(aux1 >> (7 * g)) & 127], xp);
    """,
    "IQ2_XS": """
        uint q = rd16(blk + 2 + 2 * t);
        uint nib = (blk[66 + (t >> 2)] >> (4 * ((t >> 1) & 1))) & 15;
        float db = rdh(blk) * (0.5f + float(nib)) * 0.25f;
        acc += db * sgn8(grid + 8 * (q & 511), ksigns[q >> 9], xp);
    """,
    "IQ2_S": """
        uint idx = blk[2 + t] | (((blk[66 + (t >> 2)] >> (2 * (t & 3))) & 3) << 8);
        uint nib = (blk[74 + (t >> 2)] >> (4 * ((t >> 1) & 1))) & 15;
        float db = rdh(blk) * (0.5f + float(nib)) * 0.25f;
        acc += db * sgn8(grid + 8 * idx, blk[34 + t], xp);
    """,
    "IQ1_M": """
        uint s0 = rd16(blk + 48), s1 = rd16(blk + 50), s2 = rd16(blk + 52), s3 = rd16(blk + 54);
        uint dbits = (s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000);
        float d = float(as_type<half>(ushort(dbits)));
        uint k = t >> 1;
        uint sw = (k >> 2) == 0 ? s0 : ((k >> 2) == 1 ? s1 : ((k >> 2) == 2 ? s2 : s3));
        float dl = d * float(2 * ((sw >> (3 * (k & 3))) & 7) + 1);
        uint qhb = blk[32 + (t >> 1)] >> (4 * (t & 1));
        uint idx = blk[t] | ((qhb & 7) << 8);
        float delta = (qhb & 8) ? -0.125f : 0.125f;
        const device uint8_t* g = grid + 8 * idx;
        float sum = 0.0f;
        for (uint j = 0; j < 8; ++j) { sum += (float(as_type<char>(g[j])) + delta) * xp[j]; }
        acc += dl * sum;
    """,
}

_SKELETON = """
    uint row = threadgroup_position_in_grid.x;
    uint vec = threadgroup_position_in_grid.y;
    uint t = thread_position_in_threadgroup.x;
    uint nb = n_blocks[0];
    uint rows = threadgroups_per_grid.x;
    const device uint8_t* rowp = w + (ulong)row * nb * BB;
    const device float* xv = x + (ulong)vec * nb * 256;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        const device uint8_t* blk = rowp + b * BB;
        const device float* xp = xv + b * 256 + 8 * t;
        BODY
    }
    acc = simd_sum(acc);
    if (t == 0) {
        y[(ulong)vec * rows + row] = acc;
    }
"""

_kernels, _grids = {}, {}
_ksigns = None


def _grid(kind):
    """The type's grid as bytes, row-major [entries, values] (IQ1: int8 -1/0/1 stored as bytes)."""
    g = _GRID_OF[kind]
    if g not in _grids:
        import gguf.quants as q
        cls = getattr(q, g)
        if g == "IQ4_NL":
            _grids[g] = mx.array(np.array(cls.kvalues, np.int8).view(np.uint8))
            return _grids[g]
        cls.init_grid()
        _grids[g] = mx.array(np.asarray(cls.grid).reshape(cls.grid_shape).astype(np.int8).view(np.uint8).reshape(-1))
    return _grids[g]


def _signs():
    global _ksigns
    if _ksigns is None:
        import gguf.quants as q
        _ksigns = mx.array(np.frombuffer(q.IQ2_XXS.ksigns, dtype=np.uint8).copy())
    return _ksigns


_selftest_state = None  # None: not run; "running"; True: passed


def selftest(mv=None):
    """B10: the kernels sum each row with simd_sum over a 32-thread threadgroup, which assumes 32-wide SIMD groups (every
    Apple GPU so far). One tiny Q6_K matvec against its exact value at first use: 2 rows of 256 weights, all 1 (row 0)
    and 2 (row 1), x = 1..256 -> 32896 and 65792, exact in float32. Raises RuntimeError when the GPU sums otherwise."""
    global _selftest_state
    _selftest_state = "running"  # matvec below compiles its kernel without testing again
    blk = np.zeros((2, BLOCK_BYTES["Q6_K"]), np.uint8)
    blk[:, :128] = 0x11  # low 4 bits of q: 1
    blk[:, 128:192] = 0xAA  # high 2 bits of q: 2 -> q = 33, w = d * scale * (q - 32) = scale
    blk[0, 192:208], blk[1, 192:208] = 1, 2  # int8 scales
    blk[:, 208:210] = np.array([1.0], np.float16).view(np.uint8)  # d = 1
    x = mx.array(np.arange(1, QK_K + 1, dtype=np.float32))
    want, ok = np.array([32896.0, 65792.0], np.float32), False
    try:
        y = np.array((mv or matvec)("Q6_K", mx.array(blk.reshape(-1)), x, 2))
        ok = np.array_equal(y, want)
    finally:
        _selftest_state = True if ok else None  # failed: every later kernel use raises again
    if not ok:
        raise RuntimeError(f"GGUF matvec self-test failed: got {y.tolist()}, expected {want.tolist()} (the Metal kernels "
                           "assume 32-wide SIMD groups; this GPU does not match)")


def _kernel(kind):
    if _selftest_state is None:
        selftest()
    if kind not in _kernels:
        src = _SKELETON.replace("BB", str(BLOCK_BYTES[kind])).replace("BODY", _BODY[kind])
        _kernels[kind] = mx.fast.metal_kernel(name=f"matvec_{kind.lower()}",
                                              input_names=["w", "x", "grid", "ksigns", "n_blocks"],
                                              output_names=["y"], source=src, header=_HEADER)
    return _kernels[kind]


_nbs = {}


def _nb(n_blocks):
    """The kernel's n_blocks input, one MLX array per value (C10: a new mx.array per matvec, 960 per decode token,
    was host time on every layer)."""
    a = _nbs.get(n_blocks)
    if a is None:
        a = _nbs[n_blocks] = mx.array([n_blocks], dtype=mx.uint32)
        mx.eval(a)
    return a


# R1-B r3. Only batch long enough groups in the prompt. Decode retains
# exactly the old launch shape, including when the experiment is enabled.
PACKED_CALLS = 0
EXTENDED_CALLS = 0
_packed_kernels = {}


def extended_matvec(kind, w, x, rows):
    global EXTENDED_CALLS
    if kind in ("IQ2_XS", "IQ2_XXS") and x.ndim == 2 and x.shape[0] >= 16:
        EXTENDED_CALLS += 1
        return _packed_matvec(kind, w, x, rows)
    return expert_matvec(kind, w, x, rows)


def expert_matvec(kind, w, x, rows):
    """Use the packed kernel only for large expert groups, never for dense layers."""
    if x.ndim != 2 or x.shape[0] < 16 or kind not in ("IQ3_S", "IQ2_S", "IQ3_XXS"):
        return matvec(kind, w, x, rows)
    return _packed_matvec(kind, w, x, rows)


def _packed_matvec(kind, w, x, rows, *, count=True):
    n, nb = x.shape[0], x.shape[-1] // QK_K
    assert w.size == rows * nb * BLOCK_BYTES[kind], (w.size, rows, nb)

    from pockettitan.gguf_packed import packed_source

    global PACKED_CALLS
    if _selftest_state is None:
        selftest()
    if kind not in _packed_kernels:
        source = packed_source(kind, BLOCK_BYTES[kind]).replace("RR", "2").replace("VV", "4")
        # Only the last tile can be partial. Reuse four scalar inputs regardless
        # of how many distinct routing counts occur in a long prompt.
        if source.count("uint nvec = n_vec[0];") != 1:
            raise RuntimeError("Packed kernel vector count declaration changed")
        source = source.replace("uint nvec = n_vec[0];",
                                "uint nvec = (threadgroups_per_grid.y - 1) * 4 + n_vec[0];")
        _packed_kernels[kind] = mx.fast.metal_kernel(
            name=f"prefill_r2v4_{kind.lower()}",
            input_names=["w", "x", "grid", "ksigns", "n_blocks", "n_vec", "n_rows"],
            output_names=["y"], source=source, header=_HEADER)
    if count:
        PACKED_CALLS += 1
    y = _packed_kernels[kind](
        inputs=[w, x.astype(mx.float32).reshape(-1), _grid(kind), _signs(), _nb(nb),
                _nb((n - 1) % 4 + 1), _nb(rows)],
        grid=(((rows + 1) // 2) * 32, (n + 3) // 4, 1), threadgroup=(32, 1, 1),
        output_shapes=[(n * rows,)], output_dtypes=[mx.float32])[0]
    return y.reshape(n, rows)


def matvec(kind, w, x, rows):
    """y = x W^T in float32: W = `rows` rows of raw `kind` blocks in w (uint8); x float [in] -> [rows], or
    [n, in] -> [n, rows] (one threadgroup row per (output row, vector))."""
    n_blocks = x.shape[-1] // QK_K
    assert w.size == rows * n_blocks * BLOCK_BYTES[kind], (w.size, rows, n_blocks)
    n = 1 if x.ndim == 1 else x.shape[0]
    y = _kernel(kind)(inputs=[w, x.astype(mx.float32).reshape(-1), _grid(kind), _signs(), _nb(n_blocks)],
                      grid=(rows * 32, n, 1), threadgroup=(32, 1, 1), output_shapes=[(n * rows,)],
                      output_dtypes=[mx.float32])[0]
    return y if x.ndim == 1 else y.reshape(n, rows)


# C8a: the same matvec on experts stacked in one buffer (slot j = one expert as read: gate | up | down, S bytes each),
# the slot of each vector read on the GPU (no host round trip for the expert ids). Vector v uses slot slots[v] (a
# negative slot computes slot 0: the caller flags the miss) and x row v, or row 0 for every v when x is shared.
_SLOT_SKELETON = _SKELETON.replace(
    "    const device uint8_t* rowp = w + (ulong)row * nb * BB;\n    const device float* xv = x + (ulong)vec * nb * 256;",
    "    int s = slots[vec];\n"
    "    const device uint8_t* rowp = w + (ulong)(s < 0 ? 0 : s) * geo[0] + geo[1] + (ulong)row * nb * BB;\n"
    "    const device float* xv = x + (geo[2] ? 0ul : (ulong)vec * nb * 256);")
assert _SLOT_SKELETON != _SKELETON
_skernels = {}


def _slot_kernel(kind):
    if _selftest_state is None:
        selftest()
    if kind not in _skernels:
        src = _SLOT_SKELETON.replace("BB", str(BLOCK_BYTES[kind])).replace("BODY", _BODY[kind])
        _skernels[kind] = mx.fast.metal_kernel(name=f"matvec_slots_{kind.lower()}",
                                               input_names=["w", "x", "grid", "ksigns", "n_blocks", "slots", "geo"],
                                               output_names=["y"], source=src, header=_HEADER)
    return _skernels[kind]


def matvec_slots(kind, w, x, rows, slots, stride, part_off, shared):
    """y[v] = x_v W_{slots[v]}^T in float32 for v < len(slots): W_s = `rows` rows of raw `kind` blocks at byte
    s * stride + part_off of w (uint8); x [in] (shared) or [n, in]; slots int32 [n] (an mx array: may be lazy)."""
    n = slots.shape[0]
    n_blocks = x.shape[-1] // QK_K
    assert x.shape == ((n_blocks * QK_K,) if shared else (n, n_blocks * QK_K)), (x.shape, n, shared)
    assert part_off + rows * n_blocks * BLOCK_BYTES[kind] <= stride and w.size % stride == 0, (w.size, stride, part_off)
    y = _slot_kernel(kind)(inputs=[w, x.astype(mx.float32).reshape(-1), _grid(kind), _signs(),
                                   _nb(n_blocks), slots.astype(mx.int32),
                                   mx.array([stride, part_off, 1 if shared else 0], dtype=mx.uint64)],
                           grid=(rows * 32, n, 1), threadgroup=(32, 1, 1), output_shapes=[(n * rows,)],
                           output_dtypes=[mx.float32])[0]
    return y.reshape(n, rows)
