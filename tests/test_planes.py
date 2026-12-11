"""Bit-plane blobs (pockettitan/planes.py): exact round trip, 3-bit slot numerics, upgrade, in-place conversion and its
crash recovery. CPU only.   python -m unittest tests.test_planes"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pockettitan import planes as pl
from pockettitan.pack_pc import layout

CFG = dict(moe_intermediate_size=512, hidden_size=2048, num_hidden_layers=2, num_experts=5)


def slots(n, EB, P, seed=0):
    """n random v1 blobs with finite bf16 scales/biases."""
    r = np.random.default_rng(seed)
    a = r.integers(0, 256, (n, EB), dtype=np.uint8)
    for o, size in ((P.c1, 2 * P.s1), (P.c1 + 2 * P.s1 + P.c2, 2 * P.s2)):
        v = torch.from_numpy(r.normal(0, 0.05, (n, size // 2)).astype(np.float32)).to(torch.bfloat16)
        a[:, o:o + size] = v.view(torch.uint8).numpy().reshape(n, size)
    return a


class T(unittest.TestCase):
    def setUp(self):
        self.lay = layout(CFG)
        self.P, self.EB = pl.Planes(self.lay), self.lay["blob_bytes"]

    def test_sizes(self):
        self.assertEqual((self.EB, self.P.low, self.P.tail), (1769472, 1376256, 393216 + 98304))
        self.assertTrue(self.P.aligned)

    def test_blob(self):
        P, a = self.P, slots(1, self.EB, self.P)[0]
        f, full, low = (np.empty(self.EB, np.uint8) for _ in range(3))
        P.pack(a.ctypes.data, f.ctypes.data)
        P.unpack(f.ctypes.data, full.ctypes.data, 0)
        self.assertTrue(np.array_equal(a, full))
        pre = f.copy()
        pre[P.low:] = 0xAA  # a 3-bit read must not look past its prefix
        P.unpack(pre.ctypes.data, low.ctypes.data, 1)
        m2 = P.c1 + 2 * P.s1
        for o, c, s in ((0, P.c1, P.s1), (m2, P.c2, P.s2)):
            self.assertTrue(np.array_equal(low[o:o + c], a[o:o + c] & 0xEE))
            self.assertTrue(np.array_equal(low[o + c:o + c + s], a[o + c:o + c + s]))
            bf = lambda x: torch.from_numpy(x.copy()).view(torch.bfloat16)
            sc, b = bf(a[o + c:o + c + s]), bf(a[o + c + s:o + c + 2 * s])
            want = (b.float() + (sc.float() * 0.5).to(torch.bfloat16).float()).to(torch.bfloat16)
            self.assertTrue(torch.equal(bf(low[o + c + s:o + c + 2 * s]), want))
        tail = f[P.tail_off:].copy()
        P.upgrade(tail.ctypes.data, low.ctypes.data)
        self.assertTrue(np.array_equal(a, low))

    def test_convert_and_resume(self):
        n = CFG["num_hidden_layers"] * CFG["num_experts"]
        a = slots(n, self.EB, self.P, 1)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            b, j = d / "experts_pc.bin", d / "experts_pc.json"
            a.tofile(b)
            j.write_text(json.dumps(self.lay))
            quiet = lambda *x, **k: None

            class Crash(Exception):
                pass
            real = pl._save

            def crash(path, obj):  # die after the in-place write of group 2, before it is recorded
                if obj.get("done") == 6:
                    raise Crash
                real(path, obj)
            pl._save = crash
            try:
                with self.assertRaises(Crash):
                    pl.convert(d, group=3, log=quiet)
            finally:
                pl._save = real
            with open(b, "r+b") as f:  # and that write was torn
                f.seek(4 * self.EB)
                f.write(b"\0" * self.EB)
            lay = json.loads(j.read_text())  # power cut: the recorded state is one group older than the journal
            self.assertEqual(lay["done"], 3)
            lay["done"] = 0
            j.write_text(json.dumps(lay))
            with pl._lock(d / "experts_pc.lock"), self.assertRaises(RuntimeError):
                pl.convert(d, group=3, log=quiet)  # double start refused
            with self.assertRaises(RuntimeError):
                pl.convert(d, back=True, log=quiet)
            pl.convert(d, group=3, log=quiet)
            self.assertEqual(json.loads(j.read_text())["format"], "pc-blob-v2")
            x, w = np.fromfile(b, np.uint8).reshape(n, -1), np.empty(self.EB, np.uint8)
            for e in range(n):
                self.P.pack(a[e].ctypes.data, w.ctypes.data)
                self.assertTrue(np.array_equal(w, x[e]), e)
            pl.convert(d, back=True, group=4, log=quiet)
            self.assertTrue(np.array_equal(np.fromfile(b, np.uint8).reshape(n, -1), a))
            self.assertEqual(json.loads(j.read_text()), self.lay)
            self.assertFalse((d / "experts_pc.journal").exists())


if __name__ == "__main__":
    unittest.main()
