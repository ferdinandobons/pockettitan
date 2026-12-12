"""GGUF block matvec kernels (pockettitan/gguf_kernels.py) against gguf-py's numpy dequantization, on random blocks."""
import unittest

import numpy as np

try:
    import gguf
    import mlx.core as mx
    from pockettitan import gguf_kernels as gk
except ImportError:  # no MLX or no gguf-py
    gk = None


def random_blocks(kind, rows, n_blocks, seed=0):
    rng = np.random.default_rng(seed)
    nb = gk.BLOCK_BYTES[kind]
    raw = rng.integers(0, 256, size=(rows * n_blocks, nb), dtype=np.uint8)
    d = (rng.random(rows * n_blocks).astype(np.float32) * 0.02 + 0.001).astype(np.float16)
    if kind == "Q6_K":  # d at the end, after 16 int8 scales
        raw[:, 208:210] = d.view(np.uint8).reshape(-1, 2)
        return raw.reshape(rows, n_blocks * nb)
    if kind == "IQ1_M":  # the fp16 scale is spread over the top nibbles of the 4 u16 scales at the end
        sc = raw[:, 48:56].copy().view(np.uint16)
        bits = d.view(np.uint16)
        for i in range(4):
            sc[:, i] = (sc[:, i] & 0x0FFF) | (((bits >> (4 * i)) & 0xF) << 12)
        raw[:, 48:56] = sc.view(np.uint8)
    else:
        raw[:, :2] = d.view(np.uint8).reshape(-1, 2)  # every block starts with its fp16 scale
    return raw.reshape(rows, n_blocks * nb)


@unittest.skipIf(gk is None, "needs MLX and gguf-py")
class Matvec(unittest.TestCase):
    def check(self, kind, rows, cols):
        raw = random_blocks(kind, rows, cols // gk.QK_K)
        W = gguf.quants.dequantize(raw, getattr(gguf.GGMLQuantizationType, kind)).reshape(rows, cols)
        x = np.random.default_rng(1).standard_normal(cols).astype(np.float32)
        ref = W.astype(np.float64) @ x
        y = np.array(gk.matvec(kind, mx.array(raw.reshape(-1)), mx.array(x), rows))
        err = np.abs(y - ref).max() / np.abs(ref).max()
        self.assertLess(err, 1e-5, f"{kind} {rows}x{cols}: relative error {err}")

    def test_expert_shapes(self):  # gate/up of one Qwen4 expert: 512 rows x 2048; down: 2048 rows x 512
        for kind in gk.BLOCK_BYTES:
            with self.subTest(kind=kind):
                self.check(kind, 512, 2048)
                self.check(kind, 2048, 512)

    def test_several_vectors(self):  # prefill: several tokens through one expert
        raw = random_blocks("IQ2_S", 64, 2)
        W = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.IQ2_S).reshape(64, 512)
        x = np.random.default_rng(2).standard_normal((5, 512)).astype(np.float32)
        y = np.array(gk.matvec("IQ2_S", mx.array(raw.reshape(-1)), mx.array(x), 64))
        np.testing.assert_allclose(y, x @ W.T, rtol=1e-4, atol=1e-4)

    def test_packed_prompt_exact(self):
        for kind in ("IQ3_XXS", "IQ3_S", "IQ2_S", "IQ2_XS", "IQ2_XXS"):
            for n, rows, cols in [(1, 512, 2048), (15, 512, 2048), (16, 512, 2048),
                                  (17, 7, 512), (27, 2048, 512), (129, 1024, 2048)]:
                with self.subTest(kind=kind, n=n):
                    w = mx.array(random_blocks(kind, rows, cols // 256, seed=n).reshape(-1))
                    x = mx.random.normal((n, cols), key=mx.random.key(n))
                    if cols == 2048:
                        x = x.astype(mx.bfloat16)
                    ref = gk.matvec(kind, w, x, rows)
                    count = gk.PACKED_CALLS
                    y = gk.expert_matvec(kind, w, x, rows)
                    extra = kind in ("IQ2_XS", "IQ2_XXS")
                    self.assertEqual(gk.PACKED_CALLS - count, int(n >= 16 and not extra))
                    np.testing.assert_array_equal(np.array(y).view(np.uint32), np.array(ref).view(np.uint32))
                    before = gk.EXTENDED_CALLS
                    z = gk.extended_matvec(kind, w, x, rows)
                    self.assertEqual(gk.EXTENDED_CALLS - before, int(n >= 16 and extra))
                    np.testing.assert_array_equal(np.array(z).view(np.uint32), np.array(ref).view(np.uint32))

    def test_packed_full_expert(self):
        from unittest.mock import patch
        from pockettitan import gguf_experts as ge

        for fused in (False, True):
            with patch.object(ge, "FUSE_GU", fused):
                parts, blobs = {}, []
                for key, kind, rows, cols in (("gate", "IQ2_S", 512, 2048), ("up", "IQ2_S", 512, 2048),
                                               ("down", "IQ3_S", 2048, 512)):
                    raw = random_blocks(kind, rows, cols // 256, seed=len(blobs))
                    parts[key] = dict(kind=kind, nb=raw.size, out=rows)
                    blobs.append(raw.reshape(-1))
                expert = ge.GGUFExpert(np.concatenate(blobs), parts)
                packed = ge.GGUFExpert(np.concatenate(blobs), parts, packed_prefill=True)
                for n in (15, 16, 17, 18, 19, 128, 129):
                    with self.subTest(fused=fused, n=n):
                        x = mx.random.normal((n, 2048), key=mx.random.key(n)).astype(mx.bfloat16)
                        ref = expert(x)
                        before = gk.PACKED_CALLS
                        y = packed(x)
                        expected = (2 if fused else 3) if n >= 16 else 0
                        self.assertEqual(gk.PACKED_CALLS - before, expected)
                        np.testing.assert_array_equal(np.array(y.view(mx.uint16)), np.array(ref.view(mx.uint16)))

    def test_slots(self):  # C8a: experts stacked in one buffer, the slot of each vector read on the GPU
        rows, cols, pad, part_off, n_slots = 64, 512, 48, 32, 5
        for kind in ("IQ2_S", "IQ3_XXS", "IQ1_M"):
            with self.subTest(kind=kind):
                parts = [random_blocks(kind, rows, cols // gk.QK_K, seed=s).reshape(-1) for s in range(n_slots)]
                stride = part_off + parts[0].size + pad
                buf = np.random.default_rng(3).integers(0, 256, n_slots * stride, dtype=np.uint8)  # junk around
                for s, p in enumerate(parts):
                    buf[s * stride + part_off:s * stride + part_off + p.size] = p
                x = np.random.default_rng(4).standard_normal((4, cols)).astype(np.float32)
                slots = [3, 0, 4, 3]
                w, sl = mx.array(buf), mx.array(slots, dtype=mx.int32)
                # one x for every vector (gate/up), then one x per vector (down): bit-identical to matvec per expert
                y = np.array(gk.matvec_slots(kind, w, mx.array(x[0]), rows, sl, stride, part_off, True))
                for v, s in enumerate(slots):
                    ref = np.array(gk.matvec(kind, mx.array(parts[s]), mx.array(x[0]), rows))
                    np.testing.assert_array_equal(y[v], ref)
                y = np.array(gk.matvec_slots(kind, w, mx.array(x), rows, sl, stride, part_off, False))
                for v, s in enumerate(slots):
                    ref = np.array(gk.matvec(kind, mx.array(parts[s]), mx.array(x[v]), rows))
                    np.testing.assert_array_equal(y[v], ref)
                # a negative slot (absent expert) computes slot 0: no out-of-bounds read, the caller flags the miss
                y = np.array(gk.matvec_slots(kind, w, mx.array(x[1]), rows, mx.array([-1, 2], dtype=mx.int32), stride,
                                             part_off, True))
                np.testing.assert_array_equal(y[0], np.array(gk.matvec(kind, mx.array(parts[0]), mx.array(x[1]), rows)))
                np.testing.assert_array_equal(y[1], np.array(gk.matvec(kind, mx.array(parts[2]), mx.array(x[1]), rows)))


if __name__ == "__main__":
    unittest.main()
