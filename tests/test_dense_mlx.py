"""Dense models on the Mac (GOAL v6: the everyday agent's Qwen3-8B behind `pockettitan serve`).

Checks and planning need no backend; the engine test needs mlx and mlx_lm (skipped elsewhere).
python -m unittest tests.test_dense_mlx
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pockettitan import generate as g  # noqa: E402

CFG = dict(model_type="qwen3", hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
           num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6, vocab_size=97, max_position_embeddings=40960,
           rope_theta=1e6, tie_word_embeddings=True, quantization=dict(bits=4, group_size=64))


def fake_checkpoint(d, cfg=CFG, weights=b"x" * 1000):
    d = Path(d)
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "tokenizer.json").write_text("{}")
    head = json.dumps({"model.embed_tokens.weight": dict(dtype="U8", shape=[len(weights)], data_offsets=[0, len(weights)])}).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + weights)
    return d


def hw(avail=4.0, total=8.59):
    return dict(ram=dict(total_gb=total, avail_gb=avail))


class DenseCheck(unittest.TestCase):
    def test_dense_qwen3_is_supported_on_mlx_only(self):
        with tempfile.TemporaryDirectory() as d:
            fake_checkpoint(d)
            m = g.check_model(d, "mlx")
            self.assertEqual(m["problems"], [])
            self.assertTrue(m["dense"])
            self.assertIsNone(m["unpacked"])
            pc = g.check_model(d, "fast")
            self.assertTrue(any("only on the Mac" in p for p in pc["problems"]))

    def test_unquantized_dense_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            fake_checkpoint(d, dict(CFG, quantization=None))
            self.assertTrue(any("not quantized" in p for p in g.check_model(d, "mlx")["problems"]))

    def test_moe_checks_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            fake_checkpoint(d, dict(CFG, model_type="llama"))
            m = g.check_model(d, "mlx")
            self.assertFalse(m.get("dense"))
            self.assertTrue(any("not supported" in p for p in m["problems"]))


class DensePlan(unittest.TestCase):
    def m(self, d, gb):
        fake_checkpoint(d, weights=b"x" * 16)
        m = g.check_model(d, "mlx")
        m["path"] = Path(d)
        g_w = g.weights_gb
        self.addCleanup(setattr, g, "weights_gb", g_w)
        g.weights_gb = lambda p: gb  # a 4.6 GB checkpoint without writing 4.6 GB
        return m

    def test_auto_context_fits_available_memory(self):
        with tempfile.TemporaryDirectory() as d:
            st, pl, mi, why = g.configure(hw(avail=6.0), self.m(d, 4.6), "mlx", g.Options(max_ctx=g.AUTO_CTX))
            self.assertEqual(st["engine"], "mlx-dense")
            self.assertIsNone(why)
            self.assertLessEqual(4.6 + g.kv_gb(CFG, st["max_ctx"], "mlx") + g.ac.RAM_OVERHEAD_GB, 6.0)
            self.assertEqual(pl["warnings"], [])

    def test_tight_memory_warns_but_runs(self):
        with tempfile.TemporaryDirectory() as d:
            st, pl, _, why = g.configure(hw(avail=3.0), self.m(d, 4.6), "mlx", g.Options(max_ctx=g.AUTO_CTX))
            self.assertEqual(st["max_ctx"], g.DEFAULT_CTX)
            self.assertIsNone(why)
            self.assertTrue(pl["warnings"] and "swap" in pl["warnings"][0])

    def test_too_big_for_the_machine_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            st, pl, _, why = g.configure(hw(avail=3.0), self.m(d, 9.0), "mlx", g.Options(max_ctx=4096))
            self.assertIsNone(st)
            self.assertIn("more than", why)

    def test_expert_options_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(g.UserError):
                g.configure(hw(), self.m(d, 4.6), "mlx", g.Options(ram_gb=1.0))


try:
    import mlx.core as mx
    from mlx_lm.models import qwen3
except ImportError:  # PC / CI without mlx
    mx = None


@unittest.skipIf(mx is None, "needs mlx and mlx_lm")
class DenseEngine(unittest.TestCase):
    def setUp(self):
        mx.random.seed(0)
        args = qwen3.ModelArgs(**{k: v for k, v in CFG.items() if k != "quantization"})
        self.model = qwen3.Model(args)
        self.eng = g.DenseMLXEngine(model=self.model)
        self.ids = [5, 17, 3, 44, 9, 1, 60, 22]

    def full(self, ids):
        from mlx_lm.models.cache import make_prompt_cache
        return self.model(mx.array([ids]), cache=make_prompt_cache(self.model))[0, -1].astype(mx.float32)

    def test_prefill_and_steps_match_one_pass(self):
        e = self.eng
        e.prefill(self.ids[:5])
        for t in self.ids[5:]:
            h = e.step(t)
            e.update_cache()
        self.assertEqual(e._pos(), len(self.ids))
        self.assertLess(float(mx.abs(e.logits(h) - self.full(self.ids)).max()), 0.05)  # 8-bit KV against bf16

    def test_rewind_then_continue(self):
        e = self.eng
        e.prefill(self.ids)
        e.rewind(4)
        self.assertEqual(e._pos(), 4)
        h = e.prefill(self.ids[4:6])
        self.assertLess(float(mx.abs(e.logits(h) - self.full(self.ids[:6])).max()), 0.05)

    def test_reset_and_prompt_store_size(self):
        e = self.eng
        e.prefill(self.ids)
        self.assertGreater(e.prefix_bytes(len(self.ids)), 0)
        e.reset_all()
        self.assertEqual(e._pos(), 0)


if __name__ == "__main__":
    unittest.main()
