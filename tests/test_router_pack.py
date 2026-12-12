"""Preserve bit patterns and boundaries of the single MLX router transfer."""
import unittest

import numpy as np

try:
    import mlx.core as mx
    from pockettitan.fast_mlx import _unpack_router
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "needs MLX")
class RouterPack(unittest.TestCase):
    def test_slices(self):
        for sizes in ((8, 8), (8, 8, 8, 8), (0, 0), (512, 512, 0, 256, 8, 8, 0)):
            with self.subTest(sizes=sizes):
                raw = np.arange(sum(sizes), dtype=np.float32)
                raw[::3] = -0.0
                pack = mx.array(raw)
                parts = [mx.zeros((n,)) for n in sizes]
                fields = _unpack_router(pack, parts)
                reference = np.split(np.array(pack), np.cumsum(sizes)[:-1])
                self.assertEqual(len(fields), len(reference))
                for field, expected in zip(fields, reference):
                    np.testing.assert_array_equal(field.view(np.uint32), expected.view(np.uint32))
