"""Qwen4 MLX port (pockettitan/mlx_qwen4.py) on a tiny random checkpoint: the n-gram rows read from disk equal the
table's, the hash equals mlx-lm's formula, and prefill + steps with the cache give the one-pass logits, also
when the QSA indexer selects."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    from pockettitan import mlx_qwen4 as q4
except ImportError:  # no MLX (PC)
    mx = None

TEXT = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=64,
            vocab_size=128, rms_norm_eps=1e-6, eos_token_id=5,
            rope_parameters=dict(rope_theta=10000.0, partial_rotary_factor=0.5),
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
            linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=64, linear_value_head_dim=64,
            linear_conv_kernel_dim=4, hc_count=2, hc_lowrank=64, indexer_budget=2048, indexer_compress_ratio=4,
            indexer_n_heads=2, indexer_head_dim=64, indexer_kv_heads=1, ngram_size=3, heads_per_ngram=1,
            ngram_vocab_size_base=50, ple_embed_dim=128, ple_layer_ids=[2], output_gate_type="sigmoid",
            layer_types=["linear_attention"] * 3 + ["indexed_attention"])


def mlx_lm_rows(hist, n, eos, mults, sizes, hp):
    """mlx-lm's NGramEmbedding hash (models/qwen4_exp/layers.py), in MLX int64 ops."""
    history = mx.array(hist, dtype=mx.int64)
    new = history.shape[1] - (n - 1)
    tokens = [history[:, n - 1:], history[:, n - 2:n - 2 + new]]
    for s in range(2, n):
        tokens.append(mx.where(tokens[-1] == eos, eos, history[:, n - 1 - s:n - 1 - s + new]))
    m, sz = mx.array(mults, dtype=mx.int64), mx.array(sizes, dtype=mx.int64)
    mixed, rows = tokens[0] * m[0], []
    for s in range(1, n):
        mixed = mx.bitwise_xor(mixed, tokens[s] * m[s])
        rows.append(mixed[..., None] % sz[(s - 1) * hp:s * hp])
    return np.array(mx.concatenate(rows, axis=-1))


@unittest.skipIf(mx is None, "needs MLX")
class TinyQwen4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.random.seed(0)
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cfg = dict(model_type="qwen4_moe", text_config=TEXT, quantization=dict(group_size=64, bits=4))
        model = q4.Model(q4.ModelArgs.from_dict(cfg))
        nn.quantize(model, group_size=64, bits=4,
                    class_predicate=lambda p, m: hasattr(m, "to_quantized") and not p.endswith("mlp.gate"))
        flat = {k: v for k, v in _flat(model.parameters())}
        a = model.args.text
        heads, dim = (a.ngram_size - 1) * a.heads_per_ngram, a.ple_embed_dim // 2
        sizes = q4._primes_from(a.ngram_vocab_size_base, heads)
        cls.tables = []
        for h, s in enumerate(sizes):
            t = (mx.random.normal((s, dim)) * 0.5).astype(mx.bfloat16)
            w, sc, b = mx.quantize(t, group_size=64, bits=4)
            p = f"model.layers.1.ple.ple_embedding.ngram_embedding.{h}."
            flat.update({p + "weight": w, p + "scales": sc, p + "biases": b})
            cls.tables.append(mx.dequantize(w, sc, b, group_size=64, bits=4))
        mx.save_safetensors(str(d / "model.safetensors"), flat)
        (d / "config.json").write_text(json.dumps(cfg))
        cls.model, _ = q4.load(d)
        cls.ng = cls.model.layers[1].ple.ngram

    @classmethod
    def tearDownClass(cls):
        q4.close(cls.model)
        cls.tmp.cleanup()

    def test_hash_matches_mlx_lm(self):
        g = self.ng
        hist = np.array([[5, 5, 7, 9, 5, 11, 100, 127, 3]], np.int64)
        np.testing.assert_array_equal(g.table_rows(hist),
                                      mlx_lm_rows(hist, g.n, g.eos, g.mults, g.sizes.tolist(), g.hp))

    def test_rows_from_disk(self):
        g = self.ng
        rows = np.array([[[0, 1], [52, 58], [17, 3]]], np.int64)
        e = g.embed(rows)
        for t in range(3):
            for h in range(2):
                ref = self.tables[h][int(rows[0, t, h])]
                self.assertTrue(mx.array_equal(e[0, t, h * g.dim:(h + 1) * g.dim], ref).item())

    def test_prefill_and_steps_match_one_pass(self):
        ids = mx.array([[1, 7, 5, 9, 33, 64, 2, 90]])
        one = self.model(ids)
        cache = self.model.make_cache()
        parts = [self.model(ids[:, :5], cache=cache)]
        for t in range(5, ids.shape[1]):
            parts.append(self.model(ids[:, t:t + 1], cache=cache))
        inc = mx.concatenate(parts, axis=1)
        self.assertLess(mx.abs(one - inc).max().item(), 2e-3)

    def test_qsa_indexer_selects(self):  # A2: a budget of 8 tokens (2 blocks of 4) on 24 tokens of context
        from mlx_lm.models.cache import QuantizedKVCache
        idx = self.model.layers[3].self_attn.indexer
        saved = idx.token_budget, idx.block_topk
        idx.token_budget, idx.block_topk = 8, 2
        try:
            ids = mx.array([[1, 7, 5, 9, 33, 64, 2, 90, 11, 12, 40, 41, 77, 3, 8, 100, 101, 6, 66, 67, 30, 31, 32, 9]])
            one = self.model(ids)  # no cache: block keys from the raw keys at once (block_rope)
            cache = self.model.make_cache()
            parts = [self.model(ids[:, :10], cache=cache)]  # cached: block keys row by row (rope at the block start)
            for t in range(10, ids.shape[1]):
                parts.append(self.model(ids[:, t:t + 1], cache=cache))
            inc = mx.concatenate(parts, axis=1)
            self.assertLess(mx.abs(one - inc).max().item(), 2e-3)
            idx.token_budget = 4096  # the same context with every token visible differs: the indexer did select
            self.assertGreater(mx.abs(self.model(ids)[:, 12:] - one[:, 12:]).max().item(), 1e-3)
            idx.token_budget = 8
            cache = self.model.make_cache()  # 8-bit keys/values as MacEngine.new_cache, indexer keys in full
            cache[3].caches = (QuantizedKVCache(group_size=64, bits=8), cache[3].caches[1])
            q = [self.model(ids[:, :10], cache=cache)] + [self.model(ids[:, t:t + 1], cache=cache)
                                                          for t in range(10, ids.shape[1])]
            self.assertLess(mx.abs(mx.concatenate(q, axis=1) - one).max().item(), 0.1)
            self.assertEqual(cache[3].offset, ids.shape[1])
        finally:
            idx.token_budget, idx.block_topk = saved

def _flat(tree, prefix=""):
    if isinstance(tree, dict):
        for k, v in tree.items():
            yield from _flat(v, f"{prefix}{k}.")
    elif isinstance(tree, list):
        for j, v in enumerate(tree):
            yield from _flat(v, f"{prefix}{j}.")
    else:
        yield prefix[:-1], tree



class ContextCap(unittest.TestCase):  # A2: Qwen4 on the Mac takes long contexts (QSA indexer ported)
    def test_ctx_top(self):
        from pockettitan import generate
        cfg = dict(model_type="qwen4_moe", max_position_embeddings=262144)
        self.assertEqual(generate.ctx_top(cfg, "mlx"), 262144)
        self.assertEqual(generate.ctx_top(cfg, "fast"), 262144)
        self.assertEqual(generate.ctx_top(dict(model_type="qwen3_moe", max_position_embeddings=40960), "mlx"), 40960)


if __name__ == "__main__":
    unittest.main()
