"""The backend-free core (pockettitan/core): no torch or mlx imported, and the same decisions as before the move.

    python -m unittest tests.test_core
"""
import random
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pockettitan.core import policy  # noqa: E402
from pockettitan.core.lfu import LfuScores  # noqa: E402


class NoHeavyImports(unittest.TestCase):
    def test_core_imports_neither_torch_nor_mlx(self):
        code = ("import sys; import pockettitan.core.blobio, pockettitan.core.heap, pockettitan.core.lfu, pockettitan.core.policy;"
                "print(any(m in sys.modules for m in ('torch', 'mlx', 'mlx.core')))")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.strip(), "False")

    def test_mac_command_path_needs_no_torch(self):
        """Everything the Mac's chat / run / pack touches before the MLX backend: torch blocked must not matter
        (the Mac's venv has no torch; autoconfig.model_info once imported it through st_reader)."""
        code = ("import sys; sys.modules['torch'] = None; sys.modules['triton'] = None;"
                "import pockettitan.generate as g, pockettitan.autoconfig as ac, pockettitan.pack_pc, pockettitan.planes,"
                " pockettitan.tokenizer, pockettitan.core.packfile, pockettitan.cli;"
                "import json, pathlib, tempfile; d = pathlib.Path(tempfile.mkdtemp());"
                "(d / 'config.json').write_text(json.dumps(dict(model_type='qwen3_moe', num_hidden_layers=2, num_experts=4,"
                " hidden_size=64, moe_intermediate_size=64, num_experts_per_tok=2, quantization=dict(bits=4, group_size=64))));"
                "h = json.dumps({'model.embed_tokens.weight': dict(dtype='U8', shape=[4], data_offsets=[0, 4])}).encode();"
                "(d / 'm.safetensors').write_bytes(len(h).to_bytes(8, 'little') + h + b'abcd');"
                "print(ac.model_info(d)['embed_gb'] > 0)")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(out.stdout.strip(), "True", out.stderr[-2000:])

    def test_slim_model_sizes(self):
        """A slim checkpoint (experts only in experts_pc.bin, as fetched on the Mac) still has its full expert size."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT))
        from pockettitan import autoconfig as ac
        d = Path(tempfile.mkdtemp())
        (d / "config.json").write_text(json.dumps(dict(model_type="qwen3_moe", num_hidden_layers=2, num_experts=4,
                                                       hidden_size=64, moe_intermediate_size=64, num_experts_per_tok=2,
                                                       quantization=dict(bits=4, group_size=64))))
        (d / "experts_pc.json").write_text(json.dumps(dict(num_layers=2, num_experts=4, blob_bytes=1000)))
        (d / "experts_pc.bin").write_bytes(bytes(8000))
        h = json.dumps({"model.norm.weight": dict(dtype="U8", shape=[4], data_offsets=[0, 4])}).encode()
        (d / "m.safetensors").write_bytes(len(h).to_bytes(8, "little") + h + b"abcd")
        mi = ac.model_info(d)
        self.assertAlmostEqual(mi["N_e_gb"] * ac.GB, 8000, delta=1)
        self.assertGreater(mi["resident_gb"], 0)


def old_skip(now, sc, present, tau, k):  # fast.py before the move, verbatim logic
    drop = [j for j, kk in enumerate(now) if not present(kk) and sc[j] < tau]
    if len(drop) == k:
        drop.remove(max(drop, key=lambda j: sc[j]))
    return drop


def old_substitute(i, now, sc, drop, ids, ws, loc):
    spare = [(e, w) for e, w in zip(ids, ws) if (i, e) in loc and (i, e) not in now]
    used = list(zip(sorted(drop, key=lambda j: -sc[j]), spare))
    for j in drop:
        sc[j] = 0.0
    for j, (e, w) in used:
        now[j], sc[j] = (i, e), w
    return len(used)


class PolicySameAsBefore(unittest.TestCase):
    def test_random_layers(self):
        rng = random.Random(0)
        for _ in range(3000):
            k, E, i = rng.choice((8, 10)), 64, rng.randrange(48)
            now = [(i, e) for e in rng.sample(range(E), k)]
            w = [rng.random() for _ in range(k)]
            t = sum(w)
            w = [v / t for v in w]
            loc = {(i, e) for e in rng.sample(range(E), rng.randrange(E))}
            infl = {(i, e) for e in rng.sample(range(E), 3)}
            present = lambda kk: kk in loc or kk in infl  # noqa: E731
            tau = rng.choice((0.03, 0.07, 0.1, 0.5, 1.1))
            d_old, d_new = old_skip(now, w, present, tau, k), policy.skip_drop(now, w, present, tau)
            self.assertEqual(d_old, d_new)
            ids = rng.sample(range(E), 24)
            ws = sorted((rng.random() * 0.05 for _ in ids), reverse=True)
            n1, w1, s1 = list(now), list(w), old_substitute(i, list(now), list(w), d_old, ids, ws, loc)
            n2, w2 = list(now), list(w)
            n1b, w1b = list(now), list(w)
            old_substitute(i, n1b, w1b, d_old, ids, ws, loc)
            s2 = policy.substitute(i, n2, w2, d_new, ids, ws, loc.__contains__)
            self.assertEqual((n1b, w1b, s1), (n2, w2, s2))
            if d_new and sum(w2) > 0:
                t = sum(w2)
                self.assertEqual(policy.renorm(w2), [v / t for v in w2])


class LfuOrdering(unittest.TestCase):
    def test_same_victims_as_explicit_decay(self):
        """Growing increments give the order of decaying every score by `decay` per token."""
        rng = random.Random(1)
        lfu, naive, cache, cap = LfuScores(0.9), {}, set(), 20
        for _ in range(400):
            for kk in rng.sample(range(60), 8):
                naive[kk] = naive.get(kk, 0.0) + 1.0
                lfu.use(kk, kk in cache)
                if kk not in cache:
                    if len(cache) >= cap:
                        v = lfu.victim(cache.__contains__, protect=set())
                        low = min(naive.get(c, 0.0) for c in cache)
                        self.assertAlmostEqual(naive.get(v, 0.0), low, places=9)
                        cache.discard(v)
                    cache.add(kk)
                    lfu.added(kk)
            naive = {kk: v * 0.9 for kk, v in naive.items()}
            lfu.tick(cache)


class PackSameBytes(unittest.TestCase):
    """core.packfile.pack on a tiny fake checkpoint: each expert blob is gate|up weights, scales, biases, then down."""

    def test_pack(self):
        import json
        import struct
        import tempfile
        from pockettitan.core import packfile
        L, E, D, I, gs = 2, 3, 64, 64, 32
        cfg = dict(model_type="qwen3_moe", num_hidden_layers=L, num_experts=E, hidden_size=D, moe_intermediate_size=I,
                   num_experts_per_tok=2, quantization=dict(bits=4, group_size=gs))
        rng = random.Random(1)
        shapes = {"weight": lambda o, i: o * i // 2, "scales": lambda o, i: o * (i // gs) * 2, "biases": lambda o, i: o * (i // gs) * 2}
        dims = {"gate_proj": (I, D), "up_proj": (I, D), "down_proj": (D, I)}
        data, hdr, off = {}, {}, 0
        for l in range(L):
            for proj, (o, i) in dims.items():
                for part, f in shapes.items():
                    b = bytes(rng.randrange(256) for _ in range(E * f(o, i)))
                    n = f"language_model.model.layers.{l}.mlp.switch_mlp.{proj}.{part}"
                    data[n] = b
                    hdr[n] = dict(dtype="U8", shape=[E, len(b) // E], data_offsets=[off, off + len(b)])
                    off += len(b)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "config.json").write_text(json.dumps(cfg))
            h = json.dumps(hdr).encode()
            with open(d / "model.safetensors", "wb") as f:
                f.write(struct.pack("<Q", len(h)) + h)
                for n in hdr:
                    f.write(data[n])
            lay = packfile.pack(d, d / "experts_pc.bin", log=None)
            blob = (d / "experts_pc.bin").read_bytes()
            EB = lay["blob_bytes"]
            self.assertEqual(len(blob), L * E * EB)
            for l in range(L):
                for e in range(E):
                    want = b""
                    for proj, part in (("gate_proj", "weight"), ("up_proj", "weight"), ("gate_proj", "scales"), ("up_proj", "scales"),
                                       ("gate_proj", "biases"), ("up_proj", "biases"), ("down_proj", "weight"), ("down_proj", "scales"),
                                       ("down_proj", "biases")):
                        b = data[f"language_model.model.layers.{l}.mlp.switch_mlp.{proj}.{part}"]
                        k = len(b) // E
                        want += b[e * k:(e + 1) * k]
                    self.assertEqual(blob[(l * E + e) * EB:(l * E + e + 1) * EB], want)


if __name__ == "__main__":
    unittest.main()


class DarwinRamTest(unittest.TestCase):
    """E77: the Mac's available memory from vm_stat (total - (anonymous - purgeable) - wired - compressor)."""
    OUT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                3000.
Pages active:                            150000.
Pages inactive:                          140000.
Pages speculative:                         2000.
Pages wired down:                         80000.
Pages purgeable:                           1000.
Anonymous pages:                         200000.
Pages occupied by compressor:             20000.
"""

    def test_formula(self):
        from pockettitan import autoconfig as ac
        total = 8 * 2**30
        want = total - (200000 - 1000 + 80000 + 20000) * 16384
        self.assertEqual(ac._vm_avail(self.OUT, total), want)

    def test_old_vm_stat_falls_back(self):
        from pockettitan import autoconfig as ac
        out = "\n".join(l for l in self.OUT.splitlines() if not l.startswith(("Anonymous", "Pages wired")))
        self.assertEqual(ac._vm_avail(out, 8 * 2**30), (3000 + 140000 + 1000 + 2000) * 16384)

    def test_median_of_three(self):
        from unittest import mock
        from pockettitan import autoconfig as ac
        outs = iter([self.OUT.replace("200000", str(v)) for v in (210000, 190000, 200000)])
        with mock.patch.object(ac, "_run", side_effect=lambda c: str(8 * 2**30) if c[0] == "sysctl" else next(outs)), \
                mock.patch("time.sleep"):
            r = ac._darwin_ram()
        self.assertAlmostEqual(r["avail_gb"] * ac.GB, ac._vm_avail(self.OUT, 8 * 2**30))
