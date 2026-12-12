"""Automatic selection and cleanup without loading a model."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pockettitan import generate as g, long_prompt as lp
from tests.test_prefix_checkpoint import State, Tokens, run


class LongPromptTests(unittest.TestCase):
    def setUp(self):
        self.eng = State()
        self.eng.auto_long = True
        self.eng.long_prefill = Mock(side_effect=self.eng.prefill)
        self.s = g.Session(self.eng, Tokens(), 16384, set(), chunk=4096)
        self.s.slots = 1

    def test_long_then_extension_and_short(self):
        run(self.s, [1] * 14000)
        self.assertTrue(self.eng.long_prefill.called)
        self.eng.long_prefill.reset_mock()
        prev = self.s.fed[:]
        self.assertEqual(run(self.s, prev + [2] * 20).reused_tokens, len(prev))
        run(self.s, [4] * 200)
        self.eng.long_prefill.assert_not_called()

    def test_disk_boundary_stays_ordinary(self):
        self.s.store = Mock()
        self.s.store.load.return_value = None
        with patch.object(g.promptstore, "boundary", return_value=4096):
            run(self.s, [1] * 14000)
        self.s.store.save.assert_called_once()
        self.eng.long_prefill.assert_not_called()

    def test_cancel_then_short(self):
        stream = self.s.stream([1] * 14000, max_tokens=2, sampling=g.Sampling(0))
        self.assertEqual(next(stream), ("prefill", (4096, 14000)))
        stream.close()
        self.eng.long_prefill.reset_mock()
        run(self.s, [2] * 30)
        self.eng.long_prefill.assert_not_called()

    def test_shorter_and_other_chunk(self):
        run(self.s, [1] * 13999)
        self.s.chunk = 2048
        run(self.s, [2] * 14000)
        self.eng.long_prefill.assert_not_called()

    def test_restore_even_when_prefill_fails(self):
        eng = g.MLXEngine.__new__(g.MLXEngine)
        eng.e = SimpleNamespace(auto_packed=False, prompt_budget=None, prompt_trim=False, src=None)
        eng._long_verified = None

        def fail(ids):
            self.assertEqual((eng.e.prompt_budget, eng.e.prompt_trim, eng.e.auto_packed), (750000000, True, True))
            raise RuntimeError("interrupted")

        eng.prefill = fail
        with patch.object(lp, "check_kernels", return_value=True), self.assertRaises(RuntimeError):
            eng.long_prefill([1] * 512)
        self.assertEqual((eng.e.prompt_budget, eng.e.prompt_trim, eng.e.auto_packed), (None, False, False))
        eng._long_verified = None
        eng.prefill = Mock(return_value=3)
        with patch.object(lp, "check_kernels", return_value=False):
            self.assertEqual(eng.long_prefill([1] * 512), 3)
        self.assertFalse(eng._long_verified)

    def test_only_measured_hardware_and_format(self):
        src = SimpleNamespace(L=40, E=256, hidden=2048, inter=512, layers=[])
        src.layers = [{key: dict(E=256, kind="IQ3_S", inn=a, out=b)
                       for key, a, b in (("gate", 2048, 512), ("up", 2048, 512), ("down", 512, 2048))}
                      for _ in range(40)]
        eng = SimpleNamespace(src=src, packed_prefill=0, exact_slots=True, model_type="qwen4_moe", budget=1.5e9, slab=None, zc=True)
        gsq = dict(gguf="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                   ngram_gguf="Qwen4-35B-A3B-ngram-Q8_0.gguf")
        hw = "Mac14,2\n8589934592\nApple M2\n"
        with patch.dict(os.environ, {"PT_AUTO_LONG": "1"}, clear=True), patch.object(lp.ac, "_run", return_value=hw):
            self.assertFalse(lp.eligible(eng, gsq))
            with patch.object(lp, "LAYOUT", lp.hashlib.sha256(b"|".join([b"IQ3_S"] * 120)).hexdigest()):
                self.assertTrue(lp.eligible(eng, gsq))
                with patch.object(lp.ac, "_run", return_value=hw.replace("M2", "M3")):
                    self.assertFalse(lp.eligible(eng, gsq))
                with patch.dict(os.environ, {"PT_PACKED_PREFILL": "0"}):
                    self.assertFalse(lp.eligible(eng, gsq))
                for key in ("MLX_METAL_FAST_SYNCH", "MLX_MAX_OPS_PER_BUFFER", "MOE_IO_SCHED", "POCKETTITAN_MLX_BATCH"):
                    with patch.dict(os.environ, {key: "1"}):
                        self.assertFalse(lp.eligible(eng, gsq))
                with patch.dict(src.layers[-1]["down"], {"out": 512}):
                    self.assertFalse(lp.eligible(eng, gsq))
                self.assertFalse(lp.eligible(eng, {"gguf": None}))
                eng.budget = 1e9
                self.assertFalse(lp.eligible(eng, gsq))
