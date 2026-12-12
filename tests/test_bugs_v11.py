"""Regression tests for the v11 code-review bugs B4-B10 (docs/briefs/code_review_v11_decision.md, group 1).

No model, no benchmark: fake engines and tiny files; B6 and B10 use a few small MLX arrays when MLX is installed.
python -m unittest tests.test_bugs_v11
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["POCKETTITAN_MONITOR"] = "0"
from pockettitan import autoconfig as ac  # noqa: E402
from pockettitan import generate as g  # noqa: E402
from tests.test_cli import EOS, FakeEngine, FakeTok, collect, session  # noqa: E402

try:
    import gguf
except ImportError:
    gguf = None
try:
    import mlx.core as mx
except ImportError:
    mx = None

QWEN4 = dict(model_type="qwen4_moe", num_hidden_layers=40, full_attention_interval=4, num_key_value_heads=2,
             head_dim=256, max_position_embeddings=262144)


class Bugs(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    @unittest.skipIf(gguf is None, "needs gguf-py")
    def test_b4_sparse_download_missing_ranges(self):
        """A GGUF with a range manifest whose used tensors were not all fetched is reported before preload."""
        f = self.tmp / "m.gguf"
        w = gguf.GGUFWriter(str(f), "qwen4")
        for name in ("blk.0.attn.weight", "blk.1.mtp.weight", "output.weight"):
            w.add_tensor(name, np.ones(4096, np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        ts = {t.name: (int(t.data_offset), int(t.data_offset) + int(t.n_bytes)) for t in gguf.GGUFReader(str(f)).tensors}
        man = Path(str(f) + ".ranges.json")
        head = (0, ts["blk.0.attn.weight"][0])
        man.write_text(json.dumps([head, ts["blk.0.attn.weight"]]))  # interrupted: output.weight never fetched
        p = self.tmp / "model"
        p.mkdir()
        (p / "tokenizer.json").write_text("{}")
        (p / "gsq.json").write_text(json.dumps(dict(gguf=str(f), ngram_gguf=str(f))))
        cfg = dict(QWEN4, num_hidden_layers=1)  # blk.1 = the unused MTP layer
        probs = g._check_gsq(p, cfg, "mlx")["problems"]
        self.assertTrue(any("not downloaded" in x and "output.weight" in x for x in probs), probs)
        man.write_text(json.dumps([head, ts["blk.0.attn.weight"], ts["output.weight"]]))  # resumed and finished
        probs = g._check_gsq(p, cfg, "mlx")["problems"]
        self.assertFalse([x for x in probs if "not downloaded" in x], probs)
        man.unlink()  # a full download has no manifest: nothing to check
        self.assertIsNone(g.gguf_missing(f, lambda n: True))

    def test_b5_gsq_planner_respects_ram_budget(self):
        """configure_gsq applies the unified-memory budget: an explicit cache over --budget-gb is refused, and the
        automatic cache is fitted to it."""
        hw = dict(ram=dict(total_gb=8.59, avail_gb=4.0))
        m = dict(cfg=QWEN4, gsq=dict(gguf="a", ngram_gguf="b"))
        with self.assertRaises(g.UserError):
            g.configure_gsq(hw, m, g.Options(ram_gb=7.0, budget_gb=3.0))
        st, pl, mi, why = g.configure_gsq(dict(ram=dict(total_gb=32.0, avail_gb=20.0)), m, g.Options(budget_gb=5.0))
        need = st["cache_gb"] + g.GSQ_SKELETON_GB + g.kv_gb(QWEN4, st["max_ctx"], "mlx") + ac.RAM_OVERHEAD_GB
        self.assertLessEqual(need, 5.0 + 1e-6)
        st, pl, mi, why = g.configure_gsq(hw, m, g.Options(ram_budget_gb=2.0))
        self.assertIsNone(st)
        self.assertFalse(pl["ok"])
        st, pl, mi, why = g.configure_gsq(hw, m, g.Options())  # no budget: the measured default, unchanged
        self.assertEqual(st["cache_gb"], 1.5)

    def test_packed_prefill_isolates_experimental_cache(self):
        m = dict(path=self.tmp)
        with mock.patch.dict(os.environ, {}, clear=True):
            original = g.store_identity(m, {})
            os.environ["PT_PACKED_PREFILL"] = "0"
            self.assertEqual(original, g.store_identity(m, {}))
            os.environ["PT_PACKED_PREFILL"] = "1"
            self.assertNotEqual(original, g.store_identity(m, {}))
            self.assertEqual(original, g.store_identity(m, {}, packed_prefill=False))
            packed = g.store_identity(m, {})
            os.environ["PT_PACKED_PREFILL"] = "0"
            self.assertEqual(packed, g.store_identity(m, {}, packed_prefill=True))

    def test_b6_prompt_store_key_and_cache_layout(self):
        """The saved-prompt key changes with the weight files and the math switches; a saved cache whose nested
        structure differs from the engine's is not adopted."""
        p = self.tmp / "model"
        p.mkdir()
        w = p / "model.safetensors"
        w.write_bytes(b"x" * 10)
        m = dict(path=p)
        a = g.store_identity(m, {})
        w.write_bytes(b"y" * 11)  # weights replaced at the same path
        self.assertNotEqual(a, g.store_identity(m, {}))
        b = g.store_identity(m, {})
        with mock.patch.dict(os.environ, {"PT_FP32_STREAM": "1"}):
            self.assertNotEqual(b, g.store_identity(m, {}))
        if mx is None:
            return
        from mlx_lm.models.cache import KVCache, QuantizedKVCache, save_prompt_cache
        from pockettitan.mlx_qwen4 import AttnCache
        kv = mx.zeros((1, 2, 8, 64))
        saved = AttnCache(KVCache(), KVCache())  # keys and values not quantized
        saved.caches[0].update_and_fetch(kv, kv)
        saved.caches[1].update_and_fetch(kv, kv)
        f = self.tmp / "s.safetensors"
        save_prompt_cache(str(f), [saved])
        eng = g.MLXEngine.__new__(g.MLXEngine)
        eng.cache = [AttnCache(QuantizedKVCache(group_size=64, bits=8), KVCache())]
        self.assertFalse(eng.load_prefix(f, 8))
        eng.cache = [AttnCache(KVCache(), KVCache())]  # same layout: adopted
        self.assertTrue(eng.load_prefix(f, 8))

    def test_b7_side_request_parks_long_conversation(self):
        """A side prompt sharing a short head with a long state parks the state instead of throwing it away."""
        class ParkEngine(FakeEngine):
            cache = property(lambda self: self.state)

            def park(self):
                c, self.state = self.state, []
                return c

            def unpark(self, c):
                self.state = c

            @staticmethod
            def cache_bytes(c, snaps=()):
                return 13_000 * 14_000  # ~0.18 GB: within PFX_PARK_GB

        s = g.Session(ParkEngine(), FakeTok(), 32768, {EOS}, chunk=4, model_id="fake", rewind=lambda n: None)
        long = [1 + i % 200 for i in range(14000)]
        s.fed = list(long)
        side = long[:1200] + [7] * 50
        s._switch(side)
        self.assertEqual(len(s.parked), 1)
        self.assertEqual(s.parked[0]["fed"], long)
        self.assertEqual(s.fed, [])
        # no room to keep it (the only slot holds a longer conversation): the shared part is kept, as before B7
        s3 = g.Session(ParkEngine(), FakeTok(), 32768, {EOS}, chunk=4, model_id="fake", rewind=lambda n: None)
        s3.fed = list(long)
        s3.parked = [dict(cache=[], fed=[9] * 20000, ckpts=[], bytes=1)]
        s3._switch(side)
        self.assertEqual((s3.fed, len(s3.parked)), (long, 1))
        # the main conversation continuing: nothing is lost, nothing parked
        s2 = g.Session(ParkEngine(), FakeTok(), 32768, {EOS}, chunk=4, model_id="fake", rewind=lambda n: None)
        s2.fed = list(long)
        s2._switch(long + [5, 6])
        self.assertEqual(s2.parked, [])
        self.assertEqual(s2.fed, long)

    def test_b8_limits_and_cancel_at_last_prefill_event(self):
        """max_tokens 0 or negative is refused; a cancel arriving at the last prefill event emits no token."""
        s = session("hello")
        for bad in (0, -1):
            with self.assertRaises(g.UserError):
                s.room(10, bad)
        ids = list(b"user:hi") + [EOS] + list(b"assistant:")
        text, res = collect(s, ids, cancel=lambda: len(s.eng.state) >= len(ids))
        self.assertEqual(text, "")
        self.assertEqual(res.completion_tokens, 0)
        self.assertEqual(res.finish_reason, "cancelled")
        self.assertNotIn("step", s.eng.names())

    def test_b9_disk_probe_closes_handles_on_failure(self):
        """An open failing partway through the disk probe still closes the handles opened before it."""
        f = self.tmp / "blob.bin"
        f.write_bytes(b"\0" * 8192)
        closed, opened = [], []

        def fake_open(path):
            if len(opened) == 2:
                raise OSError("too many open files")
            k = len(opened)
            opened.append(k)
            return (lambda addr, size, off: size), (lambda: closed.append(k)), True

        with mock.patch.object(ac, "_open_direct", fake_open):
            with self.assertRaises(OSError):
                ac._read_blobs(f, 4096, [0, 1, 0, 1], 4)
        self.assertEqual(sorted(closed), [0, 1])

    @unittest.skipIf(mx is None or gguf is None, "needs MLX and gguf-py")
    def test_b10_matvec_selftest(self):
        """The kernels' 32-wide simd_sum is checked by one tiny matvec at first use, which fails loudly when wrong."""
        from pockettitan import gguf_kernels as gk
        gk.selftest()  # this GPU: passes
        self.assertIs(gk._selftest_state, True)
        half = lambda *a: gk.matvec(*a) * 0.5  # noqa: E731  (a GPU summing half the lanes)
        with self.assertRaises(RuntimeError):
            gk.selftest(half)
        self.assertIsNone(gk._selftest_state)  # the next kernel use tests again
        gk.selftest()
        self.assertIs(gk._selftest_state, True)


if __name__ == "__main__":
    unittest.main()
