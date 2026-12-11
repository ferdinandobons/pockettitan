"""pockettitan: run a Mixture-of-Experts LLM whose weights do not fit in RAM.

Resident in RAM: attention, routers, norms, embeddings, LM head (~0.9 GB for Qwen3-30B-A3B).
Streamed from SSD: the routed experts, one contiguous 16 KB-aligned blob per (layer, expert),
read with parallel pread() and F_NOCACHE (no double buffering in the OS page cache) into a
fixed-size expert cache with a pluggable replacement policy. While layer l runs, the router of
layer l+1 is applied to layer l's hidden state to guess and prefetch the next experts.
"""
import fcntl
import json
import os
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen3_moe import Qwen3MoeDecoderLayer
from mlx_lm.utils import load_model, load_tokenizer

F_NOCACHE = 48  # macOS fcntl: bypass the unified buffer cache for this fd
NP = {"U32": (np.uint32, mx.uint32), "F32": (np.float32, mx.float32), "BF16": (np.uint16, mx.bfloat16), "F16": (np.float16, mx.float16)}


class ExpertStore:
    """Reads expert blobs from experts.bin with a pool of threads."""

    def __init__(self, path: Path, layout: dict, threads: int = 8, fname="experts.bin"):
        self.fd = os.open(path / fname, os.O_RDONLY)
        self.q = layout.get("quant")  # None -> model default; else {"bits", "group_size"}
        # POCKETTITAN_PAGECACHE=1: keep the OS unified buffer cache (an elastic second tier that the OS
        # shrinks under memory pressure) instead of bypassing it. Default: bypass (F_NOCACHE).
        self.pagecache = os.environ.get("POCKETTITAN_PAGECACHE") == "1"
        if not self.pagecache:
            fcntl.fcntl(self.fd, F_NOCACHE, 1)
        self.blob = layout["blob_bytes"]
        self.E = layout["num_experts"]
        self.comps = layout["components"]
        self.pool = ThreadPoolExecutor(threads)
        self.bytes_read = 0
        self.bitplane = layout.get("format") == "planes3"
        self.parts = {"full": (0, self.blob)}
        if self.bitplane:  # contiguous plane ranges: A | B | C
            (a0, a), (b0, b), (c0, c) = (layout["parts"][x] for x in "ABC")
            self.parts.update({"A": (0, a), "B": (b0, b), "C": (c0, c), "AB": (0, a + b),
                               "BC": (b0, b + c), "ABC": (0, a + b + c)})
            self.level_bytes = [0, a, a + b, a + b + c]

    def _read(self, key, part="full"):
        l, e = key
        off, size = self.parts[part]
        buf = bytearray(size)
        n = os.preadv(self.fd, [buf], (l * self.E + e) * self.blob + off)
        assert n == size
        return buf

    def submit(self, key, part="full"):
        self.bytes_read += self.parts[part][1]
        return self.pool.submit(self._read, key, part)

    def to_mx(self, buf, part="full"):
        """Raw blob (or part of it) -> dict of MLX arrays (copied into MLX-owned memory).
        For a bit-plane file a full read is returned as a regular 4-bit expert."""
        out = self._parse(buf, part)
        if self.bitplane and part == "full":
            from pockettitan.bitplane import join4
            for n in ("gate_up", "down_proj"):
                out[f"{n}.weight"] = join4(out.pop(f"{n}.K"), out.pop(f"{n}.B1"), out.pop(f"{n}.B0"))
            mx.eval(*out.values())
        return out

    def _parse(self, buf, part):
        off0, size = self.parts[part]
        out = {}
        for c in self.comps:
            if not (off0 <= c["offset"] < off0 + size):
                continue
            c = dict(c, offset=c["offset"] - off0)
            npd, mxd = NP[c["dtype"]]
            a = np.frombuffer(buf, dtype=npd, count=c["nbytes"] // np.dtype(npd).itemsize,
                              offset=c["offset"]).reshape(c["shape"])
            m = mx.array(a)
            out[c["name"]] = m.view(mxd) if mxd == mx.bfloat16 else m
        mx.eval(*out.values())
        if self.q:
            out["_q"] = self.q
        return out


class ExpertCache:
    """Fixed-capacity cache of experts. Policies: lru, lfu, lfru (frequency with recency decay)."""

    def __init__(self, capacity: int, policy: str = "lru"):
        self.cap, self.policy = capacity, policy
        self.d = OrderedDict()
        self.freq = defaultdict(float)
        self.clock = 0

    def touch(self, key):
        self.clock += 1
        self.freq[key] += 1.0
        if key in self.d:
            self.d.move_to_end(key)

    def get(self, key):
        return self.d.get(key)

    def __contains__(self, key):
        return key in self.d

    def put(self, key, val, protect=()):
        if key in self.d:
            return
        while len(self.d) >= self.cap:
            self._evict(protect)
        self.d[key] = val

    def _evict(self, protect):
        if self.policy == "lru":
            for k in self.d:
                if k not in protect:
                    break
        else:  # lfu / lfru: lowest (decayed) frequency among the 64 least recent entries
            cands = [k for _, k in zip(range(64), self.d) if k not in protect] or list(self.d)
            k = min(cands, key=lambda k: self.freq[k])
        del self.d[k]

    def decay(self, factor):
        if self.policy == "lfru":
            for k in self.freq:
                self.freq[k] *= factor


class LevelCache:
    """Byte-budgeted cache of bit-plane experts at three precisions.
    Level 1 = planes A (2 bits), 2 = A+B (3 bits), 3 = exact 4 bits (codes rebuilt once).
    To free space the victim drops its lowest plane first (3->2->1) and is evicted from level 1.
    Policies: lru, lfu (frequency with exponential decay)."""

    def __init__(self, budget, level_bytes, policy="lru", downgrade=True):
        self.budget, self.sz, self.policy = budget, level_bytes, policy
        # downgrade=False: evict whole entries. Exact-only decoding never uses levels 1-2, and under
        # LRU a downgraded victim stays least-recent, so it is evicted next anyway: pure overhead.
        self.downgrade = downgrade
        self.d = OrderedDict()  # key -> [level, weights]
        self.freq = defaultdict(float)
        self.used = self.uses = 0
        self.downgrades = self.evictions = 0

    def level(self, k):
        e = self.d.get(k)
        return e[0] if e else 0

    def touch(self, k):
        self.uses += 1
        if self.policy == "lfu" and self.uses % (48 * 8) == 0:
            for x in self.freq:
                self.freq[x] *= 0.98
        self.freq[k] += 1.0
        if k in self.d:
            self.d.move_to_end(k)

    def put(self, k, level, w, protect=()):
        need = self.sz[level] - self.sz[self.level(k)]
        while self.used + need > self.budget:
            if not self._shrink(protect | {k}):
                break
        self.d[k] = [level, w]
        self.d.move_to_end(k)
        self.used += need

    def _shrink(self, protect):
        cands = []
        for c in self.d:
            if c not in protect:
                cands.append(c)
                if self.policy == "lru" or len(cands) >= 64:
                    break
        if not cands:
            return False
        v = cands[0] if self.policy == "lru" else min(cands, key=lambda c: self.freq[c])
        lvl, w = self.d[v]
        self.used -= self.sz[lvl] - self.sz[lvl - 1]
        if lvl == 1 or not self.downgrade:
            self.used -= self.sz[lvl - 1]
            del self.d[v]
            self.evictions += 1
            return True
        self.downgrades += 1
        nw = {k2: x for k2, x in w.items() if not k2.endswith((".weight", ".B1"))}
        if lvl == 3:
            from pockettitan.bitplane import split4
            for n in ("gate_up", "down_proj"):
                nw[f"{n}.K"], nw[f"{n}.B1"] = split4(w[f"{n}.weight"])
        self.d[v] = [lvl - 1, nw]
        return True

    def view(self, k):
        lvl, w = self.d[k]
        return dict(w, _level=lvl)


class Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.hits = self.misses = self.prefetch_hits = self.prefetch_issued = 0
        self.skipped = self.low_loads = self.low_hits = 0
        self.routed = self.low_routed = self.msb_routed = self.msb3_routed = 0  # per (token, slot) selections
        self.reads = defaultdict(int)  # part -> count (planes mode)
        self.level_uses = defaultdict(int)  # precision level actually used -> count
        self.io_wait = 0.0
        self.draft_used = self.draft_skipped = 0  # draft mode: routed experts used from cache / skipped


class Engine:
    def __init__(self, path, cache_gb=3.0, policy="lru", threads=8, prefetch=True,
                 prefetch_k=8, trace=False, skip_tau=0.0, low_tau=0.0, low_bits=None,
                 low_cache_gb=0.3, static=False, msb_tau=0.0, msb_alpha=-0.3097, msb_beta=2.0253,
                 planes_tau=None, msb3_tau=0.0, err_budget=None):
        """skip_tau: a routed expert with normalized score < skip_tau that is NOT in RAM is skipped
        (remaining scores renormalized). low_tau: a missing expert with score < low_tau is read
        from the low-bit copy (experts_q{low_bits}.bin) instead of the 4-bit one.
        static=True applies both rules to every routed expert, cached or not: the worst case,
        used to bound the quality loss in perplexity / MMLU runs."""
        path = Path(path)
        self.layout = json.load(open(path / "layout.json"))
        self.model, self.config = load_model(path, lazy=True, strict=False)
        self.tokenizer = load_tokenizer(path)
        self.store = ExpertStore(path, self.layout, threads)
        cap = int(cache_gb * 1e9 // self.layout["blob_bytes"])
        self.cache = ExpertCache(cap, policy)
        self.skip_tau, self.low_tau, self.static = skip_tau, low_tau, static
        # bit-plane tier: experts with score < msb_tau use only the top 2 bits of each 4-bit code,
        # reconstructed as q_hat = (4 + alpha) k + beta (affine fit, zero extra bytes)
        self.msb_tau, self.msb_alpha, self.msb_beta = msb_tau, msb_alpha, msb_beta
        self.msb3_tau = msb3_tau  # experts with msb_tau <= score < msb3_tau drop only 1 bit
        self.low = None
        if low_bits:
            lay = json.load(open(path / f"layout_q{low_bits}.json"))
            self.low = ExpertStore(path, lay, threads, fname=f"experts_q{low_bits}.bin")
            self.low_cache = ExpertCache(int(low_cache_gb * 1e9 // lay["blob_bytes"]), "lru")
        self.inflight = {}
        # bit-plane mode (planes3 file): each routed expert is used at 2, 3 or 4 bits. Levels are
        # chosen per token and layer by an error-budget allocator (err_budget; 0 = exact model):
        # minimise SSD bytes s.t. sum_j s_j^2 * eps(level_j) <= err_budget, cached planes are free.
        self.planes = err_budget
        self.planes_tau = planes_tau
        if err_budget is not None:
            assert self.store.bitplane, "run python -m pockettitan.bitplane first"
            self.lcache = LevelCache(int(cache_gb * 1e9), self.store.level_bytes, policy,
                                     downgrade=bool(err_budget) or planes_tau is not None)
            self.pinflight = {}
        self.prefetch, self.prefetch_k = prefetch, prefetch_k
        # draft mode (self-speculative decoding): decode uses only experts already in RAM, at
        # whatever level they are cached, and skips the others. Never reads the SSD.
        self.draft = False
        self.stats = Stats()
        self.trace = [] if trace else None
        self.k = self.config["num_experts_per_tok"]
        self.qargs = dict(group_size=self.config["quantization"]["group_size"],
                          bits=self.config["quantization"]["bits"])
        layers = self.model.model.layers
        for i, layer in enumerate(layers):
            nxt = layers[i + 1] if i + 1 < len(layers) else None
            layer.mlp = StreamingMoE(self, i, layer.mlp.gate, nxt)
            layer.__class__ = StreamDecoderLayer
        mx.eval(self.model.parameters())

    # ---- expert fetching ------------------------------------------------
    def _collect(self, key, protect):
        """Wait for an in-flight read and move it into the cache."""
        fut = self.inflight.pop(key)
        t = time.perf_counter()
        buf = fut.result()
        self.stats.io_wait += time.perf_counter() - t
        w = self.store.to_mx(buf)
        self.cache.put(key, w, protect)
        return w

    def issue_prefetch(self, keys):
        for key in keys:
            if key not in self.cache and key not in self.inflight:
                self.inflight[key] = self.store.submit(key)
                self.stats.prefetch_issued += 1

    def fetch(self, layer, experts):
        if self.planes is not None:  # prefill in bit-plane mode: exact 4-bit experts
            ws = self.planes_fetch(layer, experts, [1.0] * len(experts), need_all=3)
            return {int(e): w for e, w in zip(experts, ws)}
        keys = [(layer, int(e)) for e in experts]
        protect = set(keys)
        out = {}
        for key in keys:  # submit all misses first so the SSD sees parallel reads
            if key in self.cache:
                self.stats.hits += 1
            elif key in self.inflight:
                self.stats.prefetch_hits += 1
            else:
                self.stats.misses += 1
                self.inflight[key] = self.store.submit(key)
        for key in keys:
            self.cache.touch(key)
            out[key[1]] = self.cache.get(key) if key in self.cache else self._collect(key, protect)
        # move finished prefetches into the cache without blocking
        for key in [k for k, f in self.inflight.items() if f.done()]:
            self._collect(key, protect)
        return out

    # ---- bit-plane mode -----------------------------------------------------
    READ = {(0, 1): "A", (0, 2): "AB", (0, 3): "ABC", (1, 2): "B", (1, 3): "BC", (2, 3): "C"}

    def allocate(self, have, scores):
        """Levels for one layer's routed experts: start from what is cached (min level 1) and
        upgrade, greedily by error removed per byte, until sum s^2 eps(level) <= budget."""
        from pockettitan.bitplane import LEVEL_ERR as eps
        if self.planes_tau is not None:  # threshold rule: 2 bits below tau, exact 4 bits above
            return [3 if s >= self.planes_tau else max(h, 1) for h, s in zip(have, scores)]
        lv = [max(h, 1) for h in have]
        err = sum(s * s * eps[l] for s, l in zip(scores, lv))
        while err > self.planes + 1e-12:
            j = max((i for i in range(len(lv)) if lv[i] < 3),
                    key=lambda i: scores[i] ** 2 * (eps[lv[i]] - eps[lv[i] + 1]), default=None)
            if j is None:
                break
            err -= scores[j] ** 2 * (eps[lv[j]] - eps[lv[j] + 1])
            lv[j] += 1
        return lv

    def _psubmit(self, k, have, need):
        part = self.READ[(have, need)]
        self.pinflight[k] = (self.store.submit(k, part), part, need)
        self.stats.reads[part] += 1

    def _pcollect(self, k, protect):
        from pockettitan.bitplane import join4
        fut, part, need = self.pinflight.pop(k)
        t = time.perf_counter()
        buf = fut.result()
        self.stats.io_wait += time.perf_counter() - t
        have = self.lcache.level(k)
        start = {"A": 0, "AB": 0, "ABC": 0, "B": 1, "BC": 1, "C": 2}[part]
        if have != start:  # evicted/changed meanwhile: drop, the caller re-requests if needed
            return
        new = self.store.to_mx(buf, part)
        w = dict(self.lcache.d[k][1]) if have else {}
        w.update(new)
        if need == 3:
            for n in ("gate_up", "down_proj"):
                w[f"{n}.weight"] = join4(w.pop(f"{n}.K"), w.pop(f"{n}.B1"), w.pop(f"{n}.B0"))
            mx.eval(w["gate_up.weight"], w["down_proj.weight"])
        self.lcache.put(k, need, w, protect)

    def planes_fetch(self, layer, experts, scores, need_all=None):
        keys = [(layer, int(e)) for e in experts]
        protect = set(keys)
        have = [self.lcache.level(k) for k in keys]
        need = [need_all] * len(keys) if need_all else self.allocate(have, list(scores))
        for k, h, n in zip(keys, have, need):
            if h >= n:
                self.stats.hits += 1
            elif k in self.pinflight:
                self.stats.prefetch_hits += 1
            else:
                self.stats.misses += 1
                self._psubmit(k, h, n)
        out = []
        for k, n in zip(keys, need):
            self.lcache.touch(k)
            if k in self.pinflight:
                self._pcollect(k, protect)
            while self.lcache.level(k) < n:  # prefetched at a lower level, or evicted
                self._psubmit(k, self.lcache.level(k), n)
                self._pcollect(k, protect)
            lv = self.lcache.level(k)
            self.stats.level_uses[lv] += 1
            out.append(self.lcache.view(k))
        for k in [k for k, v in self.pinflight.items() if v[0].done()]:
            self._pcollect(k, protect)
        return out

    def planes_prefetch(self, layer, experts, scores):
        keys = [(layer, int(e)) for e in experts]
        have = [self.lcache.level(k) for k in keys]
        for k, h, n in zip(keys, have, self.allocate(have, list(scores))):
            if h < n and k not in self.pinflight:
                self._psubmit(k, h, n)
                self.stats.prefetch_issued += 1

    def draft_weights(self, layer, experts):
        """Draft mode: cached weights of each routed expert (any level) or None. No reads, no
        cache updates (the draft must not change what the exact model will find in RAM)."""
        out = []
        for e in experts:
            k = (layer, int(e))
            if self.planes is not None:
                w = self.lcache.view(k) if self.lcache.level(k) else None
                if w is not None:
                    self.stats.level_uses[f"draft{w['_level']}"] += 1
            else:
                w = self.cache.get(k)
            out.append(w)
            if w is None:
                self.stats.draft_skipped += 1
            else:
                self.stats.draft_used += 1
        return out

    def resident(self, key):
        return key in self.cache or key in self.inflight

    def plan(self, layer, experts, scores):
        """Tier of each routed expert: 'full' (4-bit), 'low' (low-bit copy) or 'skip'."""
        tiers = []
        for e, sc in zip(experts, scores):
            if not self.static and self.resident((layer, int(e))):
                tiers.append("full")
            elif sc < self.skip_tau:
                tiers.append("skip")
            elif self.low is not None and sc < self.low_tau:
                tiers.append("low")
            elif sc < self.msb_tau:
                tiers.append("msb")
            elif sc < self.msb3_tau:
                tiers.append("msb3")
            else:
                tiers.append("full")
        return tiers

    # affine reconstruction of q from its top bits: q_hat = (2^d + alpha_d) * (q >> d) + beta_d
    DROP = {2: (0xCCCCCCCC, 0.0, 1.5), 1: (0xEEEEEEEE, 0.0, 0.5)}  # midpoint rule (bitplane.py, E20)

    def msb_view(self, w, drop=2):
        """4-bit expert -> the expert rebuilt from its top (4-drop) bits, in 4-bit form for MLX:
        codes q' = 2^d k (low bits cleared), scale s(1 + alpha/2^d), bias b + s*beta."""
        mask, alpha, beta = self.DROP[drop]
        out = {"_q": w.get("_q")} if "_q" in w else {}
        for n in ("gate_up", "down_proj"):
            sc = w[f"{n}.scales"]
            out[f"{n}.weight"] = w[f"{n}.weight"] & mx.array(mask, dtype=mx.uint32)
            out[f"{n}.scales"] = (sc * (1 + alpha / 2 ** drop)).astype(sc.dtype)
            out[f"{n}.biases"] = (w[f"{n}.biases"] + sc * beta).astype(sc.dtype)
        return out

    def fetch_low(self, layer, experts):
        out, pending = {}, {}
        for e in experts:
            key = (layer, int(e))
            if key in self.low_cache:
                self.stats.low_hits += 1
                out[int(e)] = self.low_cache.get(key)
            else:
                self.stats.low_loads += 1
                pending[key] = self.low.submit(key)
        for key, fut in pending.items():
            t = time.perf_counter()
            buf = fut.result()
            self.stats.io_wait += time.perf_counter() - t
            w = self.low.to_mx(buf)
            self.low_cache.put(key, w)
            out[key[1]] = w
        return out

    # ---- generation -----------------------------------------------------
    def _ids(self, prompt):
        """A chat prompt (str) or a list of token ids."""
        if not isinstance(prompt, str):
            return [int(t) for t in prompt]
        msgs = [{"role": "user", "content": prompt}]
        return self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True)

    def _eos(self):
        return set(self.tokenizer.eos_token_ids) if self.tokenizer is not None else set()

    def _decode(self, toks):
        return self.tokenizer.decode(toks) if self.tokenizer is not None else None

    def generate(self, prompt, max_tokens=64, verbose=True):
        from mlx_lm.models.cache import make_prompt_cache
        ids = self._ids(prompt)
        eos = self._eos()
        verbose = verbose and self.tokenizer is not None
        cache = make_prompt_cache(self.model)
        t0 = time.perf_counter()
        logits = self.model(mx.array(ids)[None], cache=cache)
        tok = mx.argmax(logits[0, -1]).item()
        ttft = time.perf_counter() - t0
        out, self.stats_decode = [tok], Stats()
        self.stats.reset()
        b0 = self.store.bytes_read
        t1 = time.perf_counter()
        for _ in range(max_tokens - 1):
            if tok in eos:
                break
            logits = self.model(mx.array([[tok]]), cache=cache)
            tok = mx.argmax(logits[0, -1]).item()
            out.append(tok)
            if verbose:
                print(self.tokenizer.decode([tok]), end="", flush=True)
        dt = time.perf_counter() - t1
        n = len(out) - 1
        s = self.stats
        res = dict(prompt_tokens=len(ids), gen_tokens=n, ttft_s=ttft, decode_tok_s=n / dt,
                   hit_rate=(s.hits + s.prefetch_hits) / max(1, s.hits + s.misses + s.prefetch_hits),
                   cache_hits=s.hits, prefetch_hits=s.prefetch_hits, misses=s.misses,
                   prefetch_issued=s.prefetch_issued, io_wait_s=s.io_wait, decode_s=dt,
                   skipped=s.skipped, low_loads=s.low_loads, low_hits=s.low_hits,
                   reads=dict(s.reads), level_uses=dict(s.level_uses),
                   peak_mlx_gb=mx.get_peak_memory() / 1e9, tokens=out, text=self._decode(out),
                   decode_mb_per_token=(self.store.bytes_read - b0) / 1e6 / max(1, n))
        return res

    def generate_speculative(self, prompt, max_tokens=64, gamma=4, verbose=True):
        """Lossless self-speculative greedy decoding.
        Draft: gamma greedy tokens from the same model in draft mode (experts in RAM only, at
        their cached level; missing experts skipped, router weights renormalized; zero SSD
        reads); its KV entries are trimmed afterwards. Verify: one batched forward of the exact
        model (every expert at 4 bits, T>1 path) over [tok, d1..d_gamma]; keep the longest
        prefix where the exact argmax equals the draft, append the exact model's next token,
        and trim the KV cache back to exact entries only. Output = greedy output of the exact
        model, whatever the draft does; the draft only changes speed."""
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        ids = self._ids(prompt)
        eos = self._eos()
        verbose = verbose and self.tokenizer is not None
        cache = make_prompt_cache(self.model)
        t0 = time.perf_counter()
        logits = self.model(mx.array(ids)[None], cache=cache)
        tok = mx.argmax(logits[0, -1]).item()
        ttft = time.perf_counter() - t0
        out = [tok]
        self.stats.reset()
        b0 = self.store.bytes_read
        accepted, draft_s, verify_s, draft_bytes = [], 0.0, 0.0, 0
        t1 = time.perf_counter()
        while len(out) < max_tokens and tok not in eos:
            g = min(gamma, max_tokens - len(out) - 1)  # the round also yields one exact token
            # ---- draft (no SSD) ----
            td, rb = time.perf_counter(), self.store.bytes_read
            drafts, t = [], tok
            self.draft = True
            try:
                for _ in range(g):
                    t = mx.argmax(self.model(mx.array([[t]]), cache=cache)[0, -1]).item()
                    drafts.append(t)
                    if t in eos:
                        break
            finally:
                self.draft = False
            trim_prompt_cache(cache, len(drafts))  # draft KV entries are approximate
            draft_bytes += self.store.bytes_read - rb
            draft_s += time.perf_counter() - td
            # ---- verify (exact, batched) ----
            tv = time.perf_counter()
            logits = self.model(mx.array([[tok] + drafts]), cache=cache)
            exact = mx.argmax(logits[0], axis=-1).tolist()  # exact[i] follows [tok, d1..d_i]
            n = 0
            while n < len(drafts) and drafts[n] == exact[n]:
                n += 1
            trim_prompt_cache(cache, len(drafts) - n)  # keep tok, d1..dn (all exact)
            verify_s += time.perf_counter() - tv
            new = drafts[:n] + [exact[n]]
            accepted.append(n)
            for t in new:
                if len(out) >= max_tokens:
                    break
                out.append(t)
                if verbose:
                    print(self.tokenizer.decode([t]), end="", flush=True)
                if t in eos:
                    break
            tok = out[-1]
        dt = time.perf_counter() - t1
        n = len(out) - 1
        s = self.stats
        return dict(prompt_tokens=len(ids), gen_tokens=n, ttft_s=ttft, decode_tok_s=n / dt,
                    decode_s=dt, gamma=gamma, rounds=len(accepted), accepted_per_round=accepted,
                    mean_accepted=sum(accepted) / max(1, len(accepted)),
                    tokens_per_round=n / max(1, len(accepted)), draft_s=draft_s, verify_s=verify_s,
                    ssd_bytes=self.store.bytes_read - b0, draft_ssd_bytes=draft_bytes,
                    draft_used=s.draft_used, draft_skipped=s.draft_skipped,
                    cache_hits=s.hits, misses=s.misses, io_wait_s=s.io_wait,
                    reads=dict(s.reads), level_uses={str(k): v for k, v in s.level_uses.items()},
                    peak_mlx_gb=mx.get_peak_memory() / 1e9, tokens=out, text=self._decode(out))


class StreamDecoderLayer(Qwen3MoeDecoderLayer):
    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h), h)


class StreamingMoE(nn.Module):
    def __init__(self, engine, idx, gate, next_layer):
        super().__init__()
        self.gate = gate
        # plain attributes, kept out of the MLX module tree
        object.__setattr__(self, "_eng", engine)
        object.__setattr__(self, "_idx", idx)
        object.__setattr__(self, "_next", [next_layer])

    def _route(self, x, gate, k):
        g = mx.softmax(gate(x), axis=-1, precise=True)
        inds = mx.argpartition(g, kth=-k, axis=-1)[..., -k:]
        sc = mx.take_along_axis(g, inds, axis=-1)
        return inds, sc / sc.sum(axis=-1, keepdims=True)

    @staticmethod
    def _mm(x, w, n):
        from pockettitan.bitplane import level_matmuls
        y = None
        for W, sc, b, bits in level_matmuls(w["_level"], w, n):
            o = mx.quantized_matmul(x, W, sc, b, group_size=64, bits=bits)
            y = o if y is None else y + o
        return y

    def _ffn(self, x, w):
        if "_level" in w:  # bit-plane expert at level 1/2/3
            gu = self._mm(x, w, "gate_up")
            g, u = mx.split(gu, 2, axis=-1)
            return self._mm(nn.silu(g) * u, w, "down_proj")
        q = w.get("_q") or self._eng.qargs
        gu = mx.quantized_matmul(x, w["gate_up.weight"], w["gate_up.scales"], w["gate_up.biases"], **q)
        g, u = mx.split(gu, 2, axis=-1)
        return mx.quantized_matmul(nn.silu(g) * u, w["down_proj.weight"], w["down_proj.scales"],
                                   w["down_proj.biases"], **q)

    def __call__(self, x, h):
        eng, k = self._eng, self._eng.k
        B, T, D = x.shape
        inds, scores = self._route(x, self.gate, k)
        nxt = self._next[0]
        guess = None
        if eng.prefetch and nxt is not None and T == 1:
            # Approximate layer l+1's routing from layer l's post-attention hidden state.
            g = mx.softmax(nxt.mlp.gate(nxt.post_attention_layernorm(h)), axis=-1)
            guess = mx.argpartition(g, kth=-eng.prefetch_k, axis=-1)[..., -eng.prefetch_k:]
            gsc = mx.take_along_axis(g, guess, axis=-1)
            gsc = gsc / gsc.sum(axis=-1, keepdims=True)
            mx.eval(inds, scores, guess, gsc)
        else:
            mx.eval(inds, scores)
        inds_np = np.array(inds).reshape(-1, k)
        sc_np = np.array(scores.astype(mx.float32)).reshape(-1, k)
        if eng.trace is not None and T == 1:
            probs = mx.softmax(self.gate(x).astype(mx.float32), axis=-1).reshape(-1)  # all experts
            eng.trace.append((self._idx, inds_np[0].tolist(), sc_np[0].tolist(),
                              np.array(guess).reshape(-1).tolist() if guess is not None else [],
                              np.round(np.array(probs), 5).tolist()))
        if eng.draft:
            assert T == 1, "draft mode is decode-only"
            ws = eng.draft_weights(self._idx, inds_np[0])
            keep = np.array([w is not None for w in ws])
            if not keep.any():
                return mx.zeros_like(x)
            w_np = np.where(keep, sc_np[0], 0.0)
            wts = mx.array(w_np / w_np.sum()).astype(x.dtype)
            y = None
            for j in np.nonzero(keep)[0]:
                o = self._ffn(x, ws[j]) * wts[int(j)]
                y = o if y is None else y + o
            return y.astype(x.dtype)
        if eng.planes is not None and T == 1:
            ws = eng.planes_fetch(self._idx, inds_np[0], sc_np[0])
            if guess is not None:
                eng.planes_prefetch(self._idx + 1, np.array(guess).reshape(-1),
                                    np.array(gsc.astype(mx.float32)).reshape(-1))
            y = None
            for j in range(k):
                o = self._ffn(x, ws[j]) * scores[..., j:j + 1].astype(x.dtype)
                y = o if y is None else y + o
            return y.astype(x.dtype)
        # tiers: computed per (token, slot); outside static mode only decode can skip/downgrade
        if T == 1 or eng.static:
            tiers = np.array([eng.plan(self._idx, inds_np[t], sc_np[t]) for t in range(B * T)])
        else:
            tiers = np.full(inds_np.shape, "full")
        keep = tiers != "skip"
        eng.stats.skipped += int((~keep).sum())
        eng.stats.routed += int(tiers.size)
        eng.stats.low_routed += int((tiers == "low").sum())
        eng.stats.msb_routed += int((tiers == "msb").sum())
        eng.stats.msb3_routed += int((tiers == "msb3").sum())
        w_np = np.where(keep, sc_np, 0.0)
        w_np = w_np / np.maximum(w_np.sum(-1, keepdims=True), 1e-9)
        wts = mx.array(w_np).astype(x.dtype)
        full_e = np.unique(inds_np[(tiers == "full") | (tiers == "msb") | (tiers == "msb3")])
        msb3_set = set(np.unique(inds_np[tiers == "msb3"]).tolist())
        low_e = np.unique(inds_np[tiers == "low"])
        msb_set = set(np.unique(inds_np[tiers == "msb"]).tolist())
        if T == 1:
            weights = {(e, "full"): w for e, w in eng.fetch(self._idx, full_e).items()}
            for e in msb_set:
                weights[(e, "msb")] = eng.msb_view(weights[(e, "full")])
            for e in msb3_set:
                weights[(e, "msb3")] = eng.msb_view(weights[(e, "full")], drop=1)
            if len(low_e):
                weights.update({(e, "low"): w for e, w in eng.fetch_low(self._idx, low_e).items()})
            if guess is not None:
                eng.issue_prefetch([(self._idx + 1, int(e)) for e in np.array(guess).reshape(-1)])
            y = None
            for j in range(k):
                if tiers[0, j] == "skip":
                    continue
                o = self._ffn(x, weights[(int(inds_np[0, j]), tiers[0, j])]) * wts[..., j:j + 1]
                y = o if y is None else y + o
            return y.astype(x.dtype)
        # prefill / scoring: group tokens by (expert, tier)
        xf = x.reshape(-1, D)
        y = mx.zeros((B * T, D), dtype=mx.float32)
        groups = ([(e, "full") for e in np.unique(inds_np[tiers == "full"])]
                  + [(e, "msb") for e in sorted(msb_set)] + [(e, "msb3") for e in sorted(msb3_set)]
                  + [(e, "low") for e in low_e])
        for chunk in [groups[i:i + 16] for i in range(0, len(groups), 16)]:
            fe = sorted({e for e, t in chunk if t in ("full", "msb", "msb3")})
            le = [e for e, t in chunk if t == "low"]
            weights = {(e, "full"): w for e, w in eng.fetch(self._idx, fe).items()}
            if le:
                weights.update({(e, "low"): w for e, w in eng.fetch_low(self._idx, le).items()})
            all_rows, outs = [], []
            for e, t in chunk:
                if t == "msb":
                    weights[(e, "msb")] = eng.msb_view(weights[(e, "full")])
                if t == "msb3":
                    weights[(e, "msb3")] = eng.msb_view(weights[(e, "full")], drop=1)
                rows, slot = np.nonzero((inds_np == e) & (tiers == t))
                ridx = mx.array(rows)
                o = self._ffn(xf[ridx], weights[(int(e), t)]) * wts.reshape(-1, k)[ridx, mx.array(slot)][:, None]
                all_rows.append(ridx)
                outs.append(o.astype(mx.float32))
            y = y.at[mx.concatenate(all_rows)].add(mx.concatenate(outs))  # one scatter per chunk
            mx.eval(y)
        return y.reshape(B, T, D).astype(x.dtype)
