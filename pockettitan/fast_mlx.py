"""Apple Silicon backend (MLX, unified memory) on the shared engine core (pockettitan/core).

Shared with the PC engine: the expert file and its layout (experts_pc.bin, pc-blob-v1), the reader (core/blobio.py,
F_NOCACHE on macOS), the cache policy (core/lfu.py: LFU with decay, as fast.py update_cache), the approximate routing
rules (core/policy.py: skip rule, substitutes), the dashboard (telemetry.py) and the light tokenizer (tokenizer.py).
Specific to this backend: the model's non-expert part runs in mlx-lm, the experts are MLX arrays in unified memory
(one tier: the PC's VRAM/RAM split collapses), and the expert math is MLX's quantized matmul.

Per MoE layer: route on the GPU, one sync to read the top-k on the host, skip/substitute, start the missing reads,
compute the resident experts asynchronously while the reads finish (mx.async_eval), then the rest. The k experts of a
layer are computed together: gate+up stacked on the output axis, down stacked on the input axis, so one quantized
matmul each returns the weighted sum (POCKETTITAN_MLX_BATCH=0: one expert at a time, for comparison).

    from pockettitan.fast_mlx import MacEngine
    eng = MacEngine("models/Qwen3-30B-A3B-Instruct-2507-4bit", cache_gb=1.5, skip_tau=0.07, sub_ranks=32)
    print(eng.generate("Hello", 64)["text"])
"""
import json
import os
import threading
import time
from bisect import bisect_left
from contextlib import ExitStack
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from concurrent.futures import CancelledError

from pockettitan import gguf_index
from pockettitan.core import policy, slot_distance
from pockettitan.core.blobio import BlobFile, read_expert
from pockettitan.core.lfu import LfuScores
from pockettitan.core.prefetch_history import PrefetchHistory

# M2 8 GB, 30B, 3 x 128 tokens: per-expert loop 2.47 tok/s (2.44-2.48) vs concatenated batch 2.32 (2.12-2.43)
BATCH = os.environ.get("POCKETTITAN_MLX_BATCH", "0") == "1"
LOAD_PROGRESS = {}  # the cache preload's progress (done, total experts), read by the terminal chat's loading bar


def _unpack_router(pack, parts):
    """Split the flat FP32 transfer by element count, including empty fields."""
    data = np.array(pack)
    fields = []
    start = 0
    for part in parts:
        end = start + part.size
        fields.append(data[start:end])
        start = end
    return fields


class ZSlot:
    """A read buffer that IS an MLX array (zero copy): the reader threads write into its memory through a numpy view,
    the expert's arrays are views of it. Saves one copy of every expert read (E68 profile: ~67 ms/token on the M2)."""
    __slots__ = ("a", "v", "off", "n")

    def __init__(self, n):
        a = mx.zeros((n + 16384,), dtype=mx.uint8, stream=mx.cpu)  # Full: a real buffer, not a broadcast
        mx.eval(a)
        v = np.array(a, copy=False)  # raises if MLX cannot hand out its memory
        off = (-v.ctypes.data) % 16384  # direct I/O alignment (Apple page size)
        self.a, self.v, self.off, self.n = a, v[off:off + n], off, n

    @property
    def ctypes(self):
        return self.v.ctypes


class SlabSlot(ZSlot):
    """C9: slot j of layer i's slab (one ZSlot holding all of the layer's expert slots, stride S, a multiple of 16 KB):
    reused in place by the layer's next read, never allocated per read."""
    __slots__ = ("i", "j")


def zero_copy_works():
    """MLX hands out a writable view of its buffer, and reads see what was written there."""
    try:
        z = ZSlot(64)
        z.v[:] = np.arange(64, dtype=np.uint8)
        return int(mx.sum(z.a[z.off:z.off + 64].astype(mx.int32)).item()) == 2016 and z.v.flags.writeable
    except Exception:  # noqa: BLE001
        return False


class Expert:
    """One expert's quantized arrays in unified memory: gate+up (stacked rows) and down, each (w, scales, biases)."""
    __slots__ = ("gu", "dn")

    def __init__(self, buf, lay):
        I, D, gs = lay["inter"], lay["hidden"], lay.get("group_size", 64)
        z = isinstance(buf, ZSlot)
        a, o = (buf.a, buf.off) if z else (buf, 0)

        def take(n, rows, bf):
            nonlocal o
            v = a[o:o + n]
            o += n
            if z:  # views of the slot's MLX buffer: no copy
                return v.view(mx.bfloat16 if bf else mx.uint32).reshape(rows, -1)
            if bf:
                return mx.array(v.view(np.uint16).reshape(rows, -1)).view(mx.bfloat16)
            return mx.array(v.view(np.uint32).reshape(rows, -1))

        R = 2 * I
        self.gu = (take(R * D // 2, R, False), take(R * (D // gs) * 2, R, True), take(R * (D // gs) * 2, R, True))
        self.dn = (take(D * I // 2, D, False), take(D * (I // gs) * 2, D, True), take(D * (I // gs) * 2, D, True))
        assert o - (buf.off if z else 0) == lay["blob_bytes"], (o, lay["blob_bytes"])

    def to_bytes(self):
        """The slot bytes again (blob order), for a bit-plane upgrade."""
        parts = [a if a.dtype == mx.uint32 else a.view(mx.uint16) for a in (*self.gu, *self.dn)]
        return np.concatenate([np.array(a).view(np.uint8).ravel() for a in parts])

    def __call__(self, x, gs, I):
        h = mx.quantized_matmul(x, *self.gu, transpose=True, group_size=gs, bits=4)
        return mx.quantized_matmul(nn.silu(h[..., :I]) * h[..., I:], *self.dn, transpose=True, group_size=gs, bits=4)


def experts_sum(exs, ws, x, gs, I):
    """sum_j ws[j] * E_j(x) for one token x (1, D): two quantized matmuls for all the experts together."""
    if not BATCH or len(exs) == 1:
        out = None
        for ex, w in zip(exs, ws):
            y = w * ex(x, gs, I)
            out = y if out is None else out + y
        return out
    k = len(exs)
    gu = [mx.concatenate([e.gu[n] for e in exs], axis=0) for n in range(3)]  # (k*2I, ...) on the output axis
    h = mx.quantized_matmul(x, *gu, transpose=True, group_size=gs, bits=4).reshape(k, 2 * I)
    a = nn.silu(h[:, :I]) * h[:, I:] * mx.array(ws, dtype=h.dtype)[:, None]
    dn = [mx.concatenate([e.dn[n] for e in exs], axis=1) for n in range(3)]  # (D, k*I) on the input axis: groups align
    return mx.quantized_matmul(a.reshape(1, k * I), *dn, transpose=True, group_size=gs, bits=4)


class MacEngine:
    @gguf_index.loading()
    def __init__(self, path, cache_gb=1.5, skip_tau=None, sub_ranks=0, prefill_tau=None, prefetch=True,
                 threads=4, decay=0.95, plane_theta=None, look=1, preload=True, log=print, profile=None, gguf=None, prefetch_tau=None, exact_slots=False, hc_guess=True, dense_gguf=None, dense_check=False, ngram_gguf=None, skeleton=False,
                 switch_interval=None, guess_log=0, prefetch_classes=False, probation=False, slabs=None, tokenizer=None):  # E68: 4 beat 8/16/32 on the M2 (the SSD saturates at queue depth 2)
        from mlx_lm.utils import load_model
        from pockettitan.tokenizer import load_tokenizer
        self.path = Path(path)
        t0 = time.time()
        self.src = None  # gguf: routed experts from a GGUF file's raw blocks (pockettitan/gguf_experts.py)
        mode = os.environ.get("PT_PACKED_PREFILL")
        self.packed_prefill = int(mode) if gguf and mode in ("1", "2") else 0
        if gguf:
            from pockettitan.gguf_experts import GGUFExperts
            c = json.load(open(self.path / "config.json"))
            self.src = GGUFExperts(gguf, (c.get("text_config") or c)["num_hidden_layers"])
            self.lay = self.src.lay()
        else:
            self.lay = json.load(open(self.path / "experts_pc.json"))
        self.planes = None
        if self.src is not None:
            pass
        elif self.lay.get("format") == "pc-blob-v2":  # bit planes (pockettitan/planes.py), as on the PC
            from pockettitan.planes import Planes
            self.planes = Planes(self.lay)
        elif self.lay.get("format") != "pc-blob-v1":
            raise RuntimeError(f"experts_pc.bin is in state {self.lay.get('format')!r}: finish with python -m pockettitan.planes")
        assert plane_theta is None or self.planes, "plane_theta needs a pc-blob-v2 file: python -m pockettitan.planes <model>"
        # point 7: guesses in classes (sure / weak) on one priority queue: demand reads, then sure guesses, then weak
        # ones (read only when nothing better waits; cancelled once their layer has routed). Needs depth 2.
        self.classes = bool(prefetch_classes and prefetch)
        if self.classes:
            look = max(look, 2)
        # probation: a guessed expert its layer then did not ask for (stale) is the first eviction victim, before
        # every LFU entry; a guess whose layer has not routed yet is the last one (evicting it wastes its read)
        self.probation = bool(probation)
        self.theta, self.low, self.look = plane_theta, set(), max(1, look)
        self.L, self.E, self.EB = self.lay["num_layers"], self.lay["num_experts"], self.lay["blob_bytes"]
        self.I, self.gs = self.lay["inter"], self.lay.get("group_size", 64)
        self.model_type = json.load(open(self.path / "config.json")).get("model_type")
        self.dense_report = None
        if dense_gguf and self.model_type != "qwen4_moe":
            raise ValueError("dense_gguf: only for qwen4_moe (pockettitan/gguf_dense.py)")
        if self.model_type == "qwen4_moe":  # not in mlx-lm 0.32: PocketTitan's port (n-gram rows read from disk)
            from pockettitan import mlx_qwen4
            # with dense_gguf the MLX directory may hold only config / tokenizer (no safetensors): the skeleton then
            # comes from config.json and every weight from the GGUF; ngram_gguf: the n-gram rows from DASLab's file
            # skeleton=True: no MLX weight even if present (the n-gram tables still from them without ngram_gguf):
            # the check that the skeleton build gives the same model before the MLX files are deleted
            weights = any(self.path.glob("model*.safetensors")) and not skeleton
            if skeleton and not dense_gguf:
                raise ValueError("skeleton needs dense_gguf")
            if not weights and not dense_gguf:
                raise FileNotFoundError(f"{self.path}: no safetensors (only usable with dense_gguf)")
            if not weights and not ngram_gguf and not skeleton:
                raise FileNotFoundError(f"{self.path}: no safetensors, so no n-gram tables: ngram_gguf is needed")
            if not weights and dense_check:
                raise ValueError("dense_check compares with the MLX checkpoint's weights: there are none")
            dense_path = (gguf if dense_gguf is True else dense_gguf) if dense_gguf else None
            if dense_gguf and not dense_path:
                raise ValueError("dense_gguf=True takes the tensors from `gguf`: none given")
            # the n-gram table's head offsets are metadata of the main GGUF (GGUFNGram checks them)
            self.model, self.config = mlx_qwen4.load(self.path, ngram_gguf=ngram_gguf, weights=weights, mlx_ngram=skeleton,
                                                     meta_gguf=dense_path or gguf)
            if dense_gguf:  # C1: every non-expert tensor from the GGUF too (pockettitan/gguf_dense.py)
                from pockettitan.gguf_dense import load_dense
                self.dense_report = load_dense(self.model, dense_path, check=dense_check, log=log)
                from pockettitan.gguf_dense import plan_affine
                plan_affine(self.model, log=log)
        else:
            self.model, self.config = load_model(self.path, lazy=True, strict=False)  # slim checkpoints have no experts
        self.tok = tokenizer if tokenizer is not None else load_tokenizer(self.path)
        layers = self.model.model.layers if hasattr(self.model, "model") else self.model.layers
        self.blocks = []
        for i, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            if mlp is None or not hasattr(mlp, "switch_mlp"):
                raise ValueError(f"layer {i}: no MoE block with switch_mlp (dense layers are not supported yet)")
            layer.mlp = StreamMoE(self, i, mlp)
            # A4 (Qwen4): the guess for this layer is its own router on what its MoE mixer makes of the streams
            object.__setattr__(layer.mlp, "_hcm", getattr(layer, "mlp_hyper_connection", None) if hc_guess else None)
            self.blocks.append(layer.mlp)
        assert len(self.blocks) == self.L, (len(self.blocks), self.L)
        for i, b in enumerate(self.blocks):  # not attributes: MLX would nest the later blocks inside block i as children
            object.__setattr__(b, "_ahead", self.blocks[i + 1:i + 1 + max(1, look)])
        mx.eval(self.model.parameters())
        self.resident_gb = sum(v.nbytes for _, v in _leaves(self.model.parameters())) / 1e9
        self.k = self.blocks[0].top_k
        self.skip_tau, self.prefill_tau, self.sub_ranks, self.do_prefetch = skip_tau, prefill_tau, sub_ranks, prefetch
        self.prefetch_tau = prefetch_tau  # M5: prefetch only guesses with router weight >= this
        self.prefetch_history = None
        if (os.environ.get("PT_PREFETCH_HISTORY") == "1" and self.src is not None
                and prefetch and self.look == 1 and not BATCH):
            self.prefetch_history = PrefetchHistory(self.E, self.src.sizes)
        self.unified, self.cache_gb, self.hc_guess = True, cache_gb, hc_guess  # for the dashboard
        if switch_interval:  # phase 0: the GIL handed to the reader threads sooner (Python's default is 5 ms)
            import sys
            sys.setswitchinterval(switch_interval)
        # phase 0 diagnostics: per-layer waits for the disk (count and ms by bucket) and, with guess_log=D, the
        # precision of the guesses d = 1..D layers ahead (router_{i+d} on hcm_{i+d}(streams of i)), no read made
        self.guess_log = int(guess_log or 0)
        # F1 (sync floor): record = a list that gets each decode layer call's host expert ids; replay = such a list,
        # consumed in order: the layer uses those ids (all resident) with the GPU's own weights and does not sync
        self.route_record, self.route_replay = None, None
        self.replay_sync_every = 0  # C8 floor (bench/mac_f1.py --sync_every): a scalar sync every k replayed layers
        # F1(b): a decode call of a few tokens (an MTP verify step) gets what one token gets: A4 guesses (the union of
        # its rows'), the end-of-layer async_eval. Off by default until measured
        self.multi_guess = False
        # C11: at each layer, the experts of the previous layer's depth-1 guess that are resident are computed on the
        # GPU right after the router sync was submitted, while the host decides; reused when routed (same kernel, same
        # input: bit-identical), dropped otherwise
        self.spec_out = os.environ.get("PT_SPEC_OUT", "0") == "1"
        self.early_shared = os.environ.get("PT_EARLY_SHARED") == "1"
        self.slice_router = os.environ.get("PT_SLICE_ROUTER") == "1"
        self.overlap_graph = os.environ.get("PT_OVERLAP_GRAPH") == "1"
        self._spec_guess, self._spec_pend = {}, None
        self.memprof = None  # bench/mac_prefill_mem.py: a callable(kind, layer, **values), called during the prompt
        self.spec_oracle = None  # C11 step 1 (bench/mac_f1.py): the recorded ids of each layer call, used as the guess
        self.slot_pool, self.slot_pool_slack = False, 0.25  # C10b: reuse a free buffer up to 25 % larger
        self.prof = None  # C10: a dict -> host seconds by section of StreamMoE (T=1 decode)
        self.partial_guess = False  # C6: layer i+1's guess after layer i's resident experts (one more sync per layer)
        self.trace = None  # a list to record decode routing into (layer, position, experts, weights, router probs)
        # C2 traces: one event per expert read [layer, expert, token, t_submit, t_done, t_request, bytes, class
        # (0 demand, 1 guess / sure, 2 weak), cancelled (1 dropped / cancelled guess, 2 guess whose queued parts became
        # demand reads), t_ready] (perf_counter_ns; 0 = did not happen). bytes: the read's size if it runs in full
        self.rtrace, self._rev, self._rlock = None, {}, threading.Lock()
        self.diag = new_diag(self.L, self.k, self.guess_log)
        self._glog = {}
        self.cfg_skip_tau = skip_tau
        # one tier (unified memory): named "B" so the dashboard and the core see the PC's RAM tier
        self.nA, self.nB = 0, max(self.k, int(cache_gb * 1e9 // (self.src.mean_bytes if self.src else self.EB)))
        # M6 exact_slots (GGUF): every expert in a buffer of its own size, the cache bounded by bytes (cache_gb), not by
        # a count of max-size slots. sizes: bytes each cached expert holds.
        self.exact_slots = bool(exact_slots and self.src is not None)
        # free (evicted) slots kept for reuse, outside the cache budget: as before for one size (4k + 16 buffers);
        # with exact slots of many sizes, as many bytes as 2k mean experts (a layer's reads and its guesses)
        self.free_cap = (2 * self.k * self.src.mean_bytes if self.exact_slots else (4 * self.k + 16) * self.EB)
        self.budget, self.sizes, self.cache_bytes = cache_gb * 1e9, {}, 0
        self.slot_distances = None
        if self.exact_slots and not slabs and os.environ.get("PT_SLOT_DISTANCE") == "1":
            self.slot_distances = slot_distance.distances(self.src.sizes)
        self.rotate_slots = self.slot_distances is None and self.exact_slots and os.environ.get("PT_ROTATE_SLOTS") == "1"
        # A long prompt touches nearly all experts. Temporarily reserve more RAM
        # for activations. Reuse normal eviction and protection at the next put.
        self.prompt_budget = None
        self.prompt_trim = os.environ.get("PT_PROMPT_TRIM") == "1"
        self.auto_packed = False
        limit = os.environ.get("PT_PROMPT_CACHE_MB")
        if limit and self.src is not None and exact_slots and not slabs:
            if int(limit) <= 0:
                raise ValueError("PT_PROMPT_CACHE_MB must be positive")
            self.prompt_budget = min(self.budget, int(limit) * 1_000_000)
        self.cache, self.loc, self.uses, self.inflight, self.prefetched = {}, {}, {}, {}, set()
        self.stale, self.dying = set(), []  # stale: see probation; dying: dropped reads with a part still running
        self.lfu = LfuScores(decay)
        self.score = self.lfu.score
        self.file = BlobFile(self.src.path if self.src else self.path / "experts_pc.bin", direct=True, threads=threads,
                             sched=threads if self.classes else None)
        self.free_bufs = []
        from pockettitan.core import warmstart
        self.profile = profile  # per-user warm start file (pockettitan/core/warmstart.py), None = off
        self.warm = warmstart.load(profile, self.L, self.E) if profile else None
        if profile:
            log(f"profile: {profile} ({len(self.warm or {})} experts used before; preloaded first)" if self.warm
                else f"profile: none yet, will be saved to {profile}")
        self.zc = os.environ.get("POCKETTITAN_MLX_ZEROCOPY", "1") != "0" and zero_copy_works()
        self.decoding, self.phase, self.cpu = False, "idle", True
        self.stats = dict(slot_distance_drops=0, slot_rotated=0, prefetch_sure=0, prefetch_weak=0, prefetch_promoted=0, tokens=0, uses=0, hitA=0, hitB=0, missC=0, prefetch_used=0, prefetch=0, prefetch_wasted=0, prefetch_cancelled=0, slot_new=0, slot_reused=0, slot_new_s=0.0, slot_bigger=0, slab_overflow=0, skipped=0,
                          substituted=0, io_wait_s=0.0, gpu_wait_s=0.0, host_s=0.0, cpu_s=0.0, disk_busy_s=0.0,
                          plane_loads=0, full_loads=0, upgrades=0, low_uses=0,
                          # C6; here from the start: generate() subtracts a snapshot of these keys taken before the decode
                          early_shared_calls=0, slice_router_calls=0, overlap_graph_experts=0, prompt_budget_chunks=0,
                          prompt_trim_bytes=0,
                          partial_guess=0, partial_guess_s=0.0, spec_made=0, spec_used=0, spec_res_missed=0,
                          routed_nonres=0, read_failed=0, **PrefetchHistory.counters())
        self.spec_layer = {}  # C11, per layer: [speculated, used, routed resident not speculated, routed not resident]
        self._live = False
        try:  # here, so the dashboard's start is not timed as the first token
            from pockettitan import telemetry
            self._live = telemetry.attach(self, self.path.name)
        except Exception:  # noqa: BLE001
            self._live = None
        # M-RAM6 2 (default since batch 3: B A A B soaks +0.2 %, swap 0; peak -0.3 GB): the allocator keeps at most
        # 0.1 GB of freed buffers (freed expert buffers must not push the Mac into swap). PT_ALLOC_GB overrides it
        alloc = float(os.environ.get("PT_ALLOC_GB") or "0.1")
        mx.set_cache_limit(int(alloc * 2**30))
        self.preload = preload
        self.slab, self._protect = None, set()
        if slabs:
            self._make_slabs(slabs)
        self.reset_all()
        self.wired_gb = self._release_wired = None
        try:
            self._finish_load(log, t0, skip_tau, sub_ranks, plane_theta, look)
        except BaseException:
            self.close(save_profile=False)
            raise

    def _finish_load(self, log, t0, skip_tau, sub_ranks, plane_theta, look):
        if log:
            cache = (f"{self.budget / 1e9:.2f} GB (exact slots, ~{self.nB} mean experts)" if self.exact_slots else
                     f"{self.nB} experts ({self.nB * self.EB / 1e9:.2f} GB of {self.L * self.E * self.EB / 1e9:.1f})")
            log(f"  loaded in {time.time() - t0:.0f}s: resident {self.resident_gb:.2f} GB, expert cache {cache}"
                f", skip_tau {skip_tau}, sub_ranks {sub_ranks}, plane_theta {plane_theta}, look {look}, batched {BATCH}, zero-copy {self.zc}")
        # F1 is process-wide. Set it last, after all fallible logging.
        from pockettitan.mlx_wired import limits
        extra = os.environ.get("PT_WIRED_EXTRA_GB") or None
        cache_b = (self.budget if self.exact_slots else self.nB * self.EB) if extra else 0
        self.wired_gb, self._release_wired = limits.acquire(mx, self.resident_gb, cache_b, extra)

    def _make_slabs(self, path):
        """C9: the expert cache as one slab per layer (slots per layer and strides from the PC's fit on the Mac
        traces, mac_assets/c8_slots_per_layer.json): a layer's read takes a free slot of its own slab or evicts the
        layer's lowest-scored expert (LFU within the layer); a table id -> slot per layer, kept for C8 (GPU routing)."""
        if not (self.zc and self.src is not None and self.exact_slots):
            raise ValueError("slabs need zero-copy buffers and GGUF experts in exact slots")
        q = json.load(open(path))
        S, n = q["stride_bytes"][:self.L], q["slots"][:self.L]
        for i in range(self.L):
            if S[i] < self.src.sizes[i] or S[i] % 16384 or n[i] < self.k:
                raise ValueError(f"{path}: layer {i}: stride {S[i]} slots {n[i]} (expert {self.src.sizes[i]} B)")
        self.slab = [ZSlot(n[i] * S[i]) for i in range(self.L)]
        self.slab_slots = []
        for i, z in enumerate(self.slab):
            row = []
            for j in range(n[i]):
                v = SlabSlot.__new__(SlabSlot)
                v.a, v.v, v.off, v.n, v.i, v.j = z.a, z.v[j * S[i]:(j + 1) * S[i]], z.off + j * S[i], S[i], i, j
                row.append(v)
            self.slab_slots.append(row)
        self.slab_S, self.slab_n = S, n
        self.budget, self.nB = sum(a * b for a, b in zip(S, n)), sum(n)
        self.table = np.full((self.L, self.E), -1, np.int32)

    def reset_all(self):
        """Expert cache back to the initial state, as the PC's reset_all: every benchmark repeat starts alike.
        preload: fill the cache spread evenly over the layers (no usage profile yet), same keys as the PC."""
        for fut, b in self.inflight.values():
            fut.exception()
        for fut, b in self.dying:
            fut.wait()
        if getattr(self, "_last_out", None) is not None or getattr(self, "_spec_pend", None):
            self._wait_tail()  # C9/C11: the preload below writes into slots these graphs may still read
        self.cache, self.loc, self.inflight, self.prefetched, self.low = {}, {}, {}, set(), set()
        self.stale, self.dying = set(), []
        self.sizes, self.cache_bytes = {}, 0
        self.slot_of, self.free_slots, self._last_out, self.free_bytes = {}, {}, None, 0
        self.slot_next = self.slot_distances[0] if self.slot_distances is not None else None
        self.free_order = [] if self.rotate_slots and self.slab is None and self.zc else None
        self._spec_guess, self._spec_pend = {}, None
        if self.slab is not None:  # C9: every slot free, no key in a layer, the table empty
            self.slab_free = [list(range(n))[::-1] for n in self.slab_n]
            self.slab_keys = [set() for _ in self.slab_n]
            self.slab_over = [set() for _ in self.slab_n]  # resident experts in buffers of their own (overflow)
            self.table.fill(-1)
            self._protect = set()
        self.lfu = LfuScores(1.0 / self.lfu.g)
        if self.prefetch_history is not None:
            self.prefetch_history.reset()
            self.stats.update(PrefetchHistory.counters())
        self._glog, self._rev = {}, {}
        self.score = self.lfu.score
        if self.preload:
            from pockettitan.core.warmstart import order  # the user's most used experts first, if a profile exists
            keys = order(self.warm, self.L, self.E, self.nB)
            LOAD_PROGRESS.update(done=0, total=len(keys))
            for j in range(0, len(keys), 64):
                LOAD_PROGRESS["done"] = j
                for kk in keys[j:j + 64]:
                    self.submit(kk)
                self.settle()
                for kk in keys[j:j + 64]:
                    if kk in self.inflight:
                        fut, b = self.inflight.pop(kk)
                        fut.result()
                        self._put(kk, self._expert(b, kk), ())
                        self._free(b)
            LOAD_PROGRESS["done"] = len(keys)
            self.prefetched.clear()
        self.file.bytes_read = 0

    # ------------------------------------------------------------------------------------------------ I/O ----
    def _buf(self, key=None):
        if self.slab is not None and key is not None:  # C9: a slot of the layer's slab (evict within the layer)
            fr = self.slab_free[key[0]]
            if not fr or self.slab_over[key[0]]:
                self._slab_evict(key[0])
            if fr:
                self.stats["slot_reused"] += 1
                return self.slab_slots[key[0]][fr.pop()]
            self.stats["slab_overflow"] += 1  # all protected: a buffer of its own
            # the other layers' overflow leaves first, or a prompt's overflow adds up over the layers (GBs over the
            # budget: every layer of a prompt needs more experts than its slots). Safe as in _recycle: an earlier
            # layer's graph was computed by this layer's router sync, a later layer's in the call before
            prot = self._protect
            for over in self.slab_over:
                for kk in [kk for kk in over if kk not in prot]:
                    self._evict(kk)
        if self.zc:  # the buffer of an evicted expert if one of this size is free, else a new MLX buffer
            n = self.src.nbytes(key) if self.exact_slots and key is not None else self.EB
            if self.slot_distances is not None and key is not None:
                self.slot_next = self.slot_distances[key[0]]
            free = self.free_slots.get(n)
            if not free and self.slot_pool and self.exact_slots:
                # C10b: the smallest free buffer that holds it, up to slot_pool_slack larger (12 expert sizes: an
                # evicted expert's buffer seldom has the size of the next read, and a new buffer costs ~0.1 ms)
                fit = [m for m, fl in self.free_slots.items() if fl and n < m <= n * (1 + self.slot_pool_slack)]
                if fit:
                    free = self.free_slots[min(fit)]
                    self.stats["slot_bigger"] += 1
            if free:
                self.stats["slot_reused"] += 1
                z = free.pop()
                if self.free_order is not None:
                    self.free_order.remove(z)
                self.free_bytes -= z.n
                return z
            self.stats["slot_new"] += 1
            t = time.perf_counter()
            z = ZSlot(n)
            self.stats["slot_new_s"] = self.stats.get("slot_new_s", 0.0) + time.perf_counter() - t
            return z
        if self.free_bufs:
            return self.free_bufs.pop()
        raw = np.empty(self.EB + 16384, np.uint8)  # 16 KB-aligned view (direct I/O, Apple page size)
        off = (-raw.ctypes.data) % 16384
        return raw[off:off + self.EB]

    def submit(self, key, prefetch=False, low=False, prio=None):
        if key in self.cache:
            return
        if key in self.inflight:
            fut = self.inflight[key][0]
            if prefetch or key not in self.prefetched:
                return
            if hasattr(fut, "promote"):  # GGUF, 3 parts: those still queued become demand reads, in the same buffer
                old = list(fut.futs) if self.rtrace is not None else None
                n = fut.promote()
                if old is not None and n and key in self._rev:  # the parts queued again are new futures
                    self._rev[key][8] = 2
                    self._watch(self._rev[key], [f for f, o in zip(fut.futs, old) if f is not o])
                if n == len(fut.futs):  # none had started: the guess read nothing, this is a miss
                    self.prefetched.discard(key)
                    self.stats["prefetch_promoted"] += 1
                return
            if fut.running() or fut.done():
                return
            if fut.cancel():  # still queued behind other prefetches: move it to the urgent queue
                self._recycle_or_free(self.inflight.pop(key)[1])
                if self.rtrace is not None and key in self._rev:
                    self._rev[key][8] = 1  # the guess's read never ran: the demand read below is a new event
                self.stats["prefetch_promoted"] += 1
            else:
                return
        b = self._buf(key)
        low = low and self.planes is not None
        kw = dict(prio=(prio or 1) if prefetch else 0) if self.classes else {}  # point 7: the read's class
        if self.src is not None:
            fut = self.src.submit(self.file, b.ctypes.data, key, urgent=not prefetch, **kw)
        else:
            fut = read_expert(self.file, self.planes, b.ctypes.data, key, self.E, self.EB, low, urgent=not prefetch,
                              layer=key[0], **kw)
        try:  # B1: the read holds its buffer until every part has ended, whoever drops the inflight entry (the reader
            fut.buf = b  # threads keep the parts alive, not the MultiFuture: each part holds it too)
            for f in getattr(fut, "futs", ()):
                f.buf = b
        except AttributeError:
            pass
        self.inflight[key] = (fut, b)
        if self.rtrace is not None:
            nb = self.src.nbytes(key) if self.src is not None else self.planes.low if low else self.EB
            ev = [key[0], key[1], self.stats["tokens"], time.perf_counter_ns(), 0, 0, int(nb),
                  (prio or 1) if prefetch else 0, 0, 0]
            self._rev[key] = ev
            self.rtrace.append(ev)
            self._watch(ev, getattr(fut, "futs", [fut]))
        (self.prefetched.add if prefetch else self.prefetched.discard)(key)
        (self.low.add if low else self.low.discard)(key)
        if self.planes is not None:
            self.stats["plane_loads" if low else "full_loads"] += 1

    def _watch(self, ev, futs):
        """C2 traces: t_done of the read = when its last part ended (on a reader thread, or here if already done)."""
        def _done(f):
            if not f.cancelled():
                t = time.perf_counter_ns()
                with self._rlock:  # the parts end on different threads
                    ev[4] = max(ev[4], t)
        for f in futs:
            f.add_done_callback(_done)

    def upgrade(self, key):
        """A 3-bit expert asked for at full precision: read only its missing plane and rebuild it (as the PC)."""
        P = self.planes
        tail = getattr(self, "_tail", None)
        if tail is None:  # one aligned buffer for every upgrade (they run one at a time, on this thread)
            raw = np.empty(P.tail + 16384, np.uint8)
            tail = self._tail = raw[(-raw.ctypes.data) % 16384:][:P.tail]
        off = (key[0] * self.E + key[1]) * self.EB + P.tail_off
        t = time.perf_counter()
        kw = dict(prio=0) if self.classes else {}  # a demand read (without it, it would sort after every guess)
        self.file.submit(tail.ctypes.data, P.tail, off, urgent=True, layer=key[0], **kw).result()
        self._waited(key[0], time.perf_counter() - t)
        slot = self.cache[key].to_bytes()
        P.upgrade(tail.ctypes.data, slot.ctypes.data)
        if self.zc:  # rebuilt in its own buffer (to_bytes copied it out; no graph still to compute reads the 3-bit
            self._wait_tail()  # expert, as in _recycle), so slot_of stays the buffer in use
            z = self.slot_of.get(key) or ZSlot(self.EB)
            z.v[:] = slot
            self.slot_of[key] = slot = z
        self.cache[key] = Expert(slot, self.lay)
        self.low.discard(key)
        self.stats["upgrades"] += 1

    def _expert(self, b, key):
        if isinstance(b, ZSlot):
            self.slot_of[key] = b  # the expert's arrays are views of it: free again when the expert is evicted
        if self.src is not None:
            from pockettitan.gguf_experts import GGUFExpert
            return GGUFExpert(b, self.src.layers[key[0]], self.packed_prefill)
        return Expert(b, self.lay)

    def present(self, key):
        return key in self.cache or key in self.inflight

    def settle(self, protect=()):
        """Reads that have finished (prefetches mostly) enter the cache, as the PC's _settle; frees their buffers.
        Neither `protect` (this layer's experts) nor the other finished reads can be the eviction victim."""
        if self.dying:  # dropped reads (unpicked guesses) whose started parts have ended: their buffers are free
            ended, alive = [], []
            for x in self.dying:  # B2: done() asked once per read (a read ending between two asks leaked its slot)
                (ended if x[0].done() else alive).append(x)
            for fut, b in ended:
                self._recycle_or_free(b)
            self.dying = alive
        done = [kk for kk, (f, _) in self.inflight.items() if f.done()]
        keep = set(protect) | set(done)
        for key in done:
            fut, b = self.inflight.pop(key)
            try:
                bad = fut.exception() is not None
            except CancelledError:
                bad = True
            if bad:  # B3: a failed (or cancelled) read, a guess mostly: its buffer goes back,
                self._recycle_or_free(b)    # the key leaves; a layer that needs it reads it again (demand read)
                self.prefetched.discard(key)
                self.stale.discard(key)
                self.low.discard(key)
                self.stats["read_failed"] += 1
                if self.rtrace is not None and key in self._rev:
                    self._rev.pop(key)[8] = 1  # its bytes never arrived; a later read of the key is a new event
                continue
            self._put(key, self._expert(b, key), keep)
            self._free(b)

    def _slab_evict(self, i):
        """C9: layer i's lowest-scored resident experts not protected (this layer's experts while it runs) leave until a
        slot of the slab is free (a prompt can need more experts in a layer than its slots: those overflow into buffers
        of their own, and evicting one frees no slab slot)."""
        prot, sc, fr = self._protect, self.lfu.score, self.slab_free[i]
        over = self.slab_over[i]
        for kk in [kk for kk in over if kk not in prot and kk in self.cache]:  # over the layer's quota: leave first
            self._evict(kk)
        while not fr:
            cand = [kk for kk in self.slab_keys[i] if kk not in prot]
            if self.probation and cand:  # point 7 as _victim: stale guesses first, pending guesses last
                st = [kk for kk in cand if kk in self.stale]
                cand = st or [kk for kk in cand if kk not in self.prefetched] or cand
            if not cand:
                return
            self._evict(min(cand, key=lambda kk: (sc.get(kk, 0.0), kk)))

    def _evict(self, v):
        del self.cache[v], self.loc[v]
        self._recycle(self.slot_of.pop(v, None))
        self.cache_bytes -= self.sizes.pop(v, 0)
        if v in self.prefetched:  # read by a guess, evicted before any layer asked for it
            self.stats["prefetch_wasted"] += 1
        self.prefetched.discard(v)
        self.stale.discard(v)
        self.low.discard(v)
        if self.slab is not None:
            self.slab_keys[v[0]].discard(v)
            self.slab_over[v[0]].discard(v)
            self.table[v] = -1

    def _recycle(self, z):
        """An evicted expert's (or a cancelled read's) ZSlot goes back to the free list. Safe to overwrite, because
        no graph still to be computed reads it. Evictions happen only after a layer's router sync, and never take
        that layer's experts (protect, A6). The victim was last used (or never) by: an earlier layer of this call,
        which the sync has computed (MLX evaluates the whole graph the router depends on); or the last layer of the
        call before, whose output this router does not depend on: one token, it was started with async_eval and is
        waited for here (_last_out; already computed in the usual case, then this costs nothing); a prompt, it is the
        caller's to evaluate or drop before the next call (see forward)."""
        self._wait_tail()
        if isinstance(z, SlabSlot):  # C9: back to its layer's free slots
            self.slab_free[z.i].append(z.j)
            return
        if z is not None and self.zc:
            # the free slots are memory outside the cache budget: bounded in bytes, not per size (GGUF experts in
            # exact slots come in a dozen sizes; 4k + 16 per size kept ~0.5 GB more than the budget, C2(b))
            if self.slot_next is not None and not self.slot_pool and z.n <= self.free_cap:
                deficit = self.free_bytes + z.n - self.free_cap
                if deficit > 0:
                    freed, count = slot_distance.make_room(self.free_slots, z.n, self.slot_next, deficit)
                    if not freed:
                        return
                    self.free_bytes -= freed
                    self.stats["slot_distance_drops"] += count
            if self.free_order is not None and z.n <= self.free_cap:
                # The free pool holds about 16 slots. Evict only idle buffers of a
                # different size, never cached experts or reads still in flight.
                while self.free_bytes + z.n > self.free_cap:
                    victim = next((v for v in self.free_order if v.n != z.n), None)
                    if victim is None:
                        return
                    self.free_order.remove(victim)
                    assert self.free_slots[victim.n][0] is victim
                    self.free_slots[victim.n].pop(0)
                    self.free_bytes -= victim.n
                    self.stats["slot_rotated"] += 1
                self.free_order.append(z)
            if self.free_bytes + z.n <= self.free_cap:
                self.free_slots.setdefault(z.n, []).append(z)
                self.free_bytes += z.n

    def _wait_tail(self):
        if self._last_out is not None:
            mx.eval(self._last_out)
            self._last_out = None
        if self._spec_pend:  # C11: speculated outputs still read the buffers of the experts they were built on
            mx.eval(*self._spec_pend)
            self._spec_pend = None

    def _recycle_or_free(self, b):
        self._recycle(b) if isinstance(b, ZSlot) else self._free(b)

    def _free(self, b):
        if self.zc:  # the expert built on it owns it now (or, if unused, MLX frees it)
            return
        if len(self.free_bufs) < 4 * self.k + 16:  # keep a few for reuse; the rest go back to the OS
            self.free_bufs.append(b)

    def get(self, key, protect, exact=True):
        """The expert, from the cache or from the disk (waiting for its read); exact: upgraded if read at 3 bits."""
        x = self._get(key, protect)
        if exact and key in self.low:
            self.upgrade(key)
            x = self.cache[key]
        return x

    def _get(self, key, protect):
        if self.rtrace is not None:
            if key not in self.cache and key not in self.inflight:
                self.submit(key)  # (as below) first: the request belongs to this read's event, not to an older one
            ev = self._rev.get(key)
            if ev is not None and not ev[5]:
                ev[5] = time.perf_counter_ns()
        x = self.cache.get(key)
        if x is not None:
            if key in self.prefetched:  # arrived through a prefetch that finished early
                self.prefetched.discard(key)
                self.stale.discard(key)
                self.stats["prefetch_used"] += 1
            else:
                self.stats["hitB"] += 1
            return x
        if key not in self.inflight:
            self.submit(key)
        fut, b = self.inflight.pop(key)
        if key in self.prefetched:  # started by the next-layer guess before this layer asked for it
            self.prefetched.discard(key)
            self.stale.discard(key)
            self.stats["prefetch_used"] += 1
        else:
            self.stats["missC"] += 1
        t = time.perf_counter()
        fut.result()
        self._waited(key[0], time.perf_counter() - t)
        if self.rtrace is not None:
            ev = self._rev.get(key)
            if ev is not None:
                ev[9] = time.perf_counter_ns()
        x = self._expert(b, key)
        self._free(b)  # mx.array copied it
        self._put(key, x, protect)
        return x

    def _waited(self, layer, w):
        """One wait of w seconds for a read of this layer: in io_wait_s, the layer's wait ms and its histogram."""
        self.stats["io_wait_s"] += w
        self.diag["wait_ms"][layer] += 1e3 * w
        self.diag["wait_hist"][layer, bisect_left(_WAIT_EDGES, 1e3 * w)] += 1

    def _slot_bytes(self, key):
        return (self.src.nbytes(key) if self.exact_slots else self.EB) + 16384  # + the alignment margin of a ZSlot

    def _full(self, key, nb=None):
        if self.exact_slots:
            return self.cache_bytes + (nb or self._slot_bytes(key)) > self.budget
        return len(self.cache) >= self.nB

    def _victim(self, protect):
        if self.probation:
            if self.stale:  # guessed, its layer routed without it: the lowest-scored of them goes first
                cache, score = self.cache, self.lfu.score
                cand = [k for k in self.stale if k in cache and k not in protect]
                if cand:
                    return min(cand, key=lambda k: (score.get(k, 0.0), k))
            pend = self.prefetched - self.stale  # guesses for layers still to route (few): evicted last
            if pend:
                v = self.lfu.victim(self.cache.__contains__, pend.union(protect))
                if v is not None:
                    return v
        return self.lfu.victim(self.cache.__contains__, protect)

    def _put(self, key, x, protect):
        # C10b: the bytes of the buffer the expert is in (a reused one can be larger); a slab slot counts as before
        z = self.slot_of.get(key) if self.slot_pool else None
        nb = z.n + 16384 if z is not None and not isinstance(z, SlabSlot) else self._slot_bytes(key)
        while self.slab is None and self.cache and self._full(key, nb):  # C9: slabs evict when a read takes a slot
            v = self._victim(protect)
            if v is None:
                break
            self._evict(v)
        if key in self.cache:
            self.cache_bytes -= self.sizes.pop(key, 0)
        self.cache[key] = x
        self.sizes[key] = nb
        self.cache_bytes += self.sizes[key]
        self.loc[key] = ("B", 0)
        self.lfu.added(key)
        if self.slab is not None:
            self.slab_keys[key[0]].add(key)
            z = self.slot_of.get(key)
            if isinstance(z, SlabSlot):
                self.table[key] = z.j
            else:
                self.slab_over[key[0]].add(key)

    def end_token(self):
        n = getattr(self, "_call_tokens", 1) or 1  # a prompt call of T tokens counts T
        self._call_tokens = 1
        self.stats["tokens"] += n
        self.stats["disk_busy_s"] = self.file.busy()  # cumulative: per-run deltas are busy seconds
        if self.phase == "prefill":  # the dashboard tells reading the prompt from writing
            self.stats["prompt_tokens"] = self.stats.get("prompt_tokens", 0) + n
        self.lfu.tick(self.cache)
        live = self._live
        if live is False:
            try:
                from pockettitan import telemetry
                live = telemetry.attach(self, self.path.name)
            except Exception:  # noqa: BLE001  never a reason to stop the engine
                live = None
            self._live = live
        if live:
            live.tick()

    # ------------------------------------------------------------------------------------------ generation ----
    def new_cache(self, kv_bits=8, kv_group=64):
        """The model's cache, with the attention layers' keys and values stored at kv_bits from the first token
        (8: half the memory, PPL +0.05 % on the 30B at 8K; 4 costs +11 %). Rewind (trim) works the same."""
        from mlx_lm.models.cache import KVCache, QuantizedKVCache, make_prompt_cache
        c = make_prompt_cache(self.model)
        if kv_bits:
            q = lambda: QuantizedKVCache(group_size=kv_group, bits=kv_bits)
            c = [q() if type(x) is KVCache else x for x in c]
            for x in c:  # Qwen4 attention (mlx_qwen4.AttnCache): keys/values quantized, the indexer's raw keys not
                if type(x).__name__ == "AttnCache":
                    x.caches = (q(), x.caches[1])
        return c

    def _trim_prompt_cache(self):
        """Release excess slots before building the first layer's activation graph."""
        if self.cache_bytes <= self.budget:
            return
        # Keep the first layer available until its route is known. In-flight and
        # cancelled reads are not part of self.cache and retain their buffers.
        keep = self._protect.union(k for k in self.cache if k[0] == 0)
        self._wait_tail()
        before = self.cache_bytes
        while self.cache_bytes > self.budget:
            victim = self._victim(keep)
            if victim is None:
                break
            self._evict(victim)
        self.stats["prompt_trim_bytes"] += before - self.cache_bytes

    def forward(self, ids, cache, decoding):
        """Logits of the last token (lazy). Evaluate them, or drop them, before the next forward: the next call
        reuses the buffers of the experts it evicts (_recycle), which this call's last layer may still read."""
        self.decoding = decoding
        self.phase = "decode" if decoding else "prefill"
        self._call_tokens = len(ids)
        if self.model_type == "qwen4_moe":  # the head on the last position only (C1: a 400 MB Q6_K kernel pass and
            if not decoding and len(ids) >= 512 and self.prompt_budget is not None:
                saved = self.budget
                self.budget = self.prompt_budget
                self.stats["prompt_budget_chunks"] += 1
                try:
                    if self.prompt_trim:
                        self._trim_prompt_cache()
                    h = self.model.model(mx.array([ids]), cache=cache)
                finally:
                    self.budget = saved
            else:
                h = self.model.model(mx.array([ids]), cache=cache)
            return self.model.lm_head(h[:, -1:])[0, -1]
        logits = self.model(mx.array([ids]), cache=cache)
        return logits[0, -1]

    def generate(self, prompt, max_tokens=128, chat=True, verbose=False, stop_s=None, ignore_eos=False, marks=None,
                 forced=None):
        """Greedy. -> dict(text, tokens, prompt_tokens, ttft_s, decode_tok_s, decode_stats: counters of the decode only).
        Soak runs: stop_s ends the decode after that many seconds, ignore_eos keeps going past EOS, marks (a list) gets
        (perf_counter, bytes read, tokens) after every decoded token. forced: token ids fed one by one instead of the
        greedy picks (teacher forcing: the same token sequence for every model, no repetition loops)."""
        if chat:
            ids = self.tok.apply_chat_template([dict(role="user", content=prompt)], add_generation_prompt=True)
        else:
            ids = self.tok.encode(prompt)
        if max_tokens < 1:  # B8: nothing to generate (a zero or negative limit used to decode one token anyway)
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        if forced is not None and len(forced) == 0:
            raise ValueError("forced must hold at least one token")
        if not ids:
            raise ValueError("empty prompt")
        cache = self.new_cache()
        t0, bp = time.perf_counter(), self.file.bytes_read
        logits = self.forward(ids, cache, decoding=False)
        tok = int(mx.argmax(logits).item())
        self.end_token()
        ttft = time.perf_counter() - t0
        eos = set(getattr(self.tok, "eos_token_ids", None) or [self.tok.eos_token_id])
        s0, b0, out = dict(self.stats), self.file.bytes_read, [tok]
        g0 = {k: v.copy() for k, v in self.diag.items()}
        p0 = set(self.prefetched)  # prefetches still pending from before this decode (the prompt, an earlier run)
        t1 = time.perf_counter()
        if forced is not None:
            max_tokens, tok, out = min(max_tokens, len(forced)), forced[0], [forced[0]]
        while len(out) < max_tokens and (ignore_eos or forced is not None or tok not in eos):
            if stop_s is not None and time.perf_counter() - t1 >= stop_s:
                break
            logits = self.forward([tok], cache, decoding=True)
            tok = int(mx.argmax(logits).item()) if forced is None else forced[len(out)]
            self.end_token()
            out.append(tok)
            if marks is not None:
                marks.append((time.perf_counter(), self.file.bytes_read, len(out)))
            if verbose:
                print(self.tok.decode([tok]), end="", flush=True)
        dt = time.perf_counter() - t1
        self.phase = "idle"
        d = {k: self.stats[k] - s0[k] for k in self.stats}
        d["bytes_read"] = self.file.bytes_read - b0
        d["prompt_bytes"] = b0 - bp
        # this decode's prefetches not asked for yet (prefetch = used + wasted + cancelled + promoted + unused_end holds per run
        # once the carried-in ones, which may be used or wasted in this run, are set apart)
        d["prefetch_unused_end"] = len(self.prefetched - p0)
        d["prefetch_carried_in"] = len(p0)
        d["diag"] = {k: v - g0[k] for k, v in self.diag.items()}
        return dict(text=self.tok.decode(out), tokens=len(out), prompt_tokens=len(ids), ttft_s=ttft,
                    decode_tok_s=(len(out) - 1) / dt if dt > 0 else 0.0, decode_stats=d)

    def save_profile(self):
        if self.profile:
            from pockettitan.core.warmstart import save
            save(self.profile, self.uses, self.L, self.E)

    def close(self, *, save_profile=True):
        with ExitStack() as cleanup:
            if self._release_wired:
                cleanup.callback(self._release_wired)
            if self.model_type == "qwen4_moe":
                from pockettitan import mlx_qwen4
                emb = self.model.model.embed_tokens
                if hasattr(emb, "close"):
                    cleanup.callback(emb.close)
                cleanup.callback(mlx_qwen4.close, self.model)
            cleanup.callback(self.file.close)
            if self._live:
                cleanup.callback(self._live.close)
            if save_profile:
                self.save_profile()


WAIT_EDGES = np.array([0.25, 0.5, 1, 2, 4, 8, 16, 32])  # ms: buckets of one wait for the disk (last: > 32 ms)
GUESS_W_EDGES = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.5])  # router weight buckets of a guess
_WAIT_EDGES, _GUESS_W_EDGES = WAIT_EDGES.tolist(), GUESS_W_EDGES.tolist()  # bisect_left = np.searchsorted (left)


def prefetch_class(d, rank, w):
    """Point 7 classes, from the phase-0 precision (256 tok x 3, Qwen4, HC guess): 1 = sure, 2 = weak, None = not read.
    Depth 1: ranks 1-5 sure (precision >= .75), 6-8 weak (.42-.66). Depth 2: ranks 1-3 with weight >= 0.2 sure
    (.74-.95), the rest not read."""
    if d == 1:
        return 1 if rank < 5 else 2
    if d == 2:
        return 1 if rank < 3 and w >= 0.2 else None
    return None


def new_diag(L, k, D):
    d = dict(wait_ms=np.zeros(L), wait_hist=np.zeros((L, len(WAIT_EDGES) + 1), np.int64))
    if D:
        nb = len(GUESS_W_EDGES) + 1
        d.update(g_rank_hit=np.zeros((D, k), np.int64), g_rank_n=np.zeros((D, k), np.int64),
                 g_w_hit=np.zeros((D, nb), np.int64), g_w_n=np.zeros((D, nb), np.int64))
    return d


def _lap(P, name, t0):
    """C10: add the time since t0 to section `name` of the profile dict P; -> now."""
    t = time.perf_counter()
    P[name] = P.get(name, 0.0) + t - t0
    return t


class StreamMoE(nn.Module):
    """Replaces an mlx-lm sparse MoE block: same routing, experts from the engine's cache / disk."""

    def __init__(self, eng, idx, block):
        super().__init__()
        self.gate = block.gate
        self.shared_expert = getattr(block, "shared_expert", None)
        self.shared_expert_gate = getattr(block, "shared_expert_gate", None)
        self.top_k = block.top_k
        self.norm_topk_prob = getattr(block, "norm_topk_prob", True)
        self.route_fp32 = getattr(block, "route_fp32", False)  # Qwen4: router logits in fp32 (as mlx-lm and the PC)
        self._eng, self._idx = eng, idx
        object.__setattr__(self, "_ahead", [])
        object.__setattr__(self, "_hcm", None)
        object.__setattr__(self, "_inj", None)
        object.__setattr__(self, "_streams", None)

    def _route(self, xf, k):
        probs = mx.softmax(self.gate(xf.astype(mx.float32) if self.route_fp32 else xf), axis=-1, precise=True)
        inds = mx.argpartition(-probs, kth=k - 1, axis=-1)[:, :k]
        sc = mx.take_along_axis(probs, inds, axis=-1)
        if self.norm_topk_prob:
            sc = sc / sc.sum(axis=-1, keepdims=True)
        return probs, inds, sc

    def __call__(self, x):
        eng, i, k = self._eng, self._idx, self.top_k
        shp = x.shape
        xf = x.reshape(-1, shp[-1])
        T = xf.shape[0]
        probs, inds, sc = self._route(xf, k)
        if eng.route_replay is not None and eng.decoding:  # F1: no routing sync; the recorded ids (all resident)
            ids = eng.route_replay.pop(0)
            if len(ids) != T:
                raise RuntimeError(f"route_replay, layer {i}: {len(ids)} recorded rows for {T}")
            want = {(i, e) for row in ids for e in row}
            eng._protect = want  # C9: as `need` below (a read for this layer must not take the slot of one of them)

            def fetch(kk):  # an evicted expert is read (blocking): the bench drops steps that read anything
                if kk in eng.cache:
                    return eng.cache[kk]
                # no sync here, so the earlier layers of this token are still a lazy graph: computed before the read,
                # which evicts (and may reuse the buffer of) an expert they read (_recycle counts on the router sync)
                mx.eval(xf)
                return eng.get(kk, want)
            object.__setattr__(self, "_streams", None)
            object.__setattr__(self, "_inj", None)
            # the weights: the GPU's own probabilities at the recorded ids, in the recorded (= the router's slot)
            # order: the same values as sc below, without relying on argpartition giving the same order again
            sc = mx.take_along_axis(probs, mx.array(ids), axis=-1)
            if self.norm_topk_prob:
                sc = sc / sc.sum(axis=-1, keepdims=True)
            out = None
            if self.shared_expert is not None:
                out = mx.sigmoid(self.shared_expert_gate(xf)) * self.shared_expert(xf)
            if T == 1:  # as the one-token path below (not BATCH): the router's order, after the shared expert
                for j, e in enumerate(ids[0]):
                    y = sc[:, j:j + 1].astype(xf.dtype) * fetch((i, e))(xf, eng.gs, eng.I)
                    out = y if out is None else out + y
            else:  # as the prompt path below, operation for operation (bf16 addition is not associative: summing
                acc, by = mx.zeros_like(xf), {}  # each row on its own gives other bits when rows share an expert)
                for r_, row in enumerate(ids):
                    for j, e in enumerate(row):
                        by.setdefault(e, ([], []))
                        by[e][0].append(r_)
                        by[e][1].append(j)
                for e, (rows, slots) in by.items():
                    ri = mx.array(rows)
                    w = sc[ri, mx.array(slots)].astype(xf.dtype)[:, None]
                    acc = acc.at[ri].add(fetch((i, e))(xf[ri], eng.gs, eng.I) * w)
                out = acc if out is None else out + acc
            if eng.replay_sync_every and (i + 1) % eng.replay_sync_every == 0:  # C8 floor: a minimal sync (a
                # scalar from this layer's router, no host decisions) every k layers: what a GPU-routed path pays
                mx.eval((probs.max() > 2.0) | (sc.min() < 0))
            return out.reshape(shp)
        P_ = eng.prof if (T == 1 and eng.decoding) else None  # C10: host time by section
        tp_ = time.perf_counter() if P_ is not None else 0.0
        if P_ is not None:
            P_["layer_calls"] = P_.get("layer_calls", 0) + 1
        tau = eng.skip_tau if eng.decoding else eng.prefill_tau
        use_sub = tau is not None and eng.sub_ranks > k and T == 1
        ahead = self._ahead
        multi = eng.multi_guess and eng.decoding and 1 < T <= 4  # F1(b)
        use_guess = eng.do_prefetch and bool(ahead) and (T == 1 or multi)
        G = eng.guess_log if T == 1 else 0
        logb = eng.blocks[i + 1:i + 1 + G] if G else []  # guesses only measured (no read): depths 1..G
        extra, made = [], []
        if use_sub:
            r = min(eng.sub_ranks, probs.shape[-1])
            si = mx.argpartition(-probs[0], kth=r - 1)[:r]
            sw = probs[0][si]
            order = mx.argsort(-sw)
            extra = [si[order], (sw[order] / mx.take_along_axis(probs, inds, axis=-1)[0].sum()).astype(mx.float32)]
        H = self._streams  # Qwen4: the hyper-connection streams this layer's MoE input was mixed from
        inj = self._inj
        object.__setattr__(self, "_streams", None)
        object.__setattr__(self, "_inj", None)
        if use_guess:  # the routers of layers i+1..i+look on this layer's input (as the PC's look); Qwen4: on what
            for blk in ahead:  # layer i+d's own mixer makes of the current streams (fast_qwen4._g1)
                n = T if multi else 1  # multi: every row's guess in one list (an expert twice is read once: present())
                xg = blk._hcm(H.reshape(-1, H.shape[-1])[:n])[0] if H is not None and blk._hcm is not None else xf[:n]
                _, gi, gw = blk._route(xg, k)
                made.append([gi.reshape(-1), gw.reshape(-1).astype(mx.float32)])
                extra += made[-1]
        tr = eng.trace is not None and T == 1 and eng.decoding
        t_l0 = time.perf_counter_ns() if tr else 0
        ps = tr and bool(ahead) and H is not None and ahead[0]._hcm is not None
        if tr:  # full router distribution of this token (fp16 on the host, 256 values per layer)
            extra += [probs[0].astype(mx.float32)]
        if ps:  # idea 4a: the next layer's router logits from each hyper-connection stream's share (hc x 256)
            sh = ahead[0]._hcm.per_stream(H.reshape(-1, H.shape[-1])[:1])[0]
            extra += [ahead[0].gate(sh.astype(mx.float32) if ahead[0].route_fp32 else sh).astype(mx.float32)]
        H0 = H if logb else None
        for d, blk in enumerate(logb):
            if d < len(made):  # the same router on the same input as the prefetch guess: its graph, not a second
                extra += made[d]  # one (guess_log then costs the GPU only the depths beyond `look`)
                continue
            xg = blk._hcm(H0.reshape(-1, H0.shape[-1])[:1])[0] if H0 is not None and blk._hcm is not None else xf[:1]
            _, gi, gw = blk._route(xg, k)
            extra += [gi[0], gw[0].astype(mx.float32)]
        if P_ is not None:
            tp_ = _lap(P_, "graph_pre", tp_)
        # one fp32 array for everything the host reads (ids are exact in fp32; numpy cannot read bfloat16 buffers):
        # one transfer per layer instead of one per piece
        parts = [inds.astype(mx.float32).reshape(-1), sc.astype(mx.float32).reshape(-1)]
        parts += [e.astype(mx.float32).reshape(-1) for e in extra]
        pack = mx.concatenate(parts)
        spec = {}
        if eng.spec_out and T == 1 and eng.decoding and not BATCH and tau is None and not eng.planes:
            sg = eng._spec_guess.pop(i, ())
            if eng.spec_oracle is not None:
                sg = eng.spec_oracle.pop(0)[0]
            for e in sg:
                x_ = eng.cache.get((i, e))
                if x_ is not None and (i, e) not in eng.low and e not in spec:
                    spec[e] = x_(xf, eng.gs, eng.I)
        if P_ is not None:
            tp_ = _lap(P_, "pack_build", tp_)
        t = time.perf_counter()
        if spec:  # C11: the router's work first, then the guessed experts: the sync below waits only for the router
            mx.async_eval(pack)
            mx.async_eval(*spec.values())
            eng._spec_pend = list(spec.values())
            eng.stats["spec_made"] += len(spec)
            eng.spec_layer.setdefault(i, [0, 0, 0, 0])[0] += len(spec)
        mx.eval(pack)  # the one sync per layer: which experts does this layer need?
        if eng.memprof is not None and not eng.decoding:
            eng.memprof("sync", i)
        t2 = time.perf_counter()
        eng.stats["gpu_wait_s"] += t2 - t  # the layer's own GPU work (attention, router) finishes here
        if P_ is not None:
            tp_ = _lap(P_, "sync", tp_)
        if eng.slice_router:
            hs = _unpack_router(pack, parts)
            eng.stats["slice_router_calls"] += 1
        else:
            hs = np.split(np.array(pack), np.cumsum([p.size for p in parts])[:-1].tolist())
        ints = lambda a: a.astype(np.int64).tolist()  # noqa: E731
        inds_h, sc_h, ex = ints(hs[0].reshape(T, k)), hs[1].reshape(T, k).tolist(), hs[2:]
        sub_h = (ints(ex[0])[k:], ex[1].tolist()[k:]) if use_sub else None
        if tr:  # the router probabilities sit just before the guess-log parts
            pi = len(ex) - 2 * len(logb) - 1 - ps
            sl = ex[pi + 1].reshape(-1, eng.blocks[0].gate.weight.shape[0]).astype(np.float16) if ps else None
            eng.trace.append([i, eng.stats["tokens"], inds_h[0][:], sc_h[0][:], ex[pi].astype(np.float16), sl,
                              t_l0, time.perf_counter_ns(), 0])
            eng._tr_io0 = eng.stats["io_wait_s"]  # C3.1 wait_ns: this layer's I/O waits, from here to its end
            ex = ex[:pi] + ex[pi + 1 + ps:]
        if P_ is not None:
            tp_ = _lap(P_, "parse", tp_)
        nl = 2 * len(logb)
        lg = ex[len(ex) - nl:] if nl else []
        ex = ex[:len(ex) - nl] if nl else ex
        if tr:  # C3: the candidates of every measured depth (guess_log), read or not: [(ids, weights)] by depth
            eng.trace[-1].append([(ints(lg[2 * d]), lg[2 * d + 1].astype(np.float32).tolist()) for d in range(len(logb))])
        ng = 2 * len(ahead) if use_guess else 0
        guess = [(ints(ex[len(ex) - ng + 2 * d]), ex[len(ex) - ng + 2 * d + 1].tolist())
                 for d in range(len(ahead))] if use_guess else []
        if eng.spec_out and guess and T == 1 and eng.decoding:
            eng._spec_guess[i + 1] = guess[0][0]
        if G:  # score the guesses made for this layer by layers i-1..i-G, then record this layer's
            true = set(inds_h[0])
            dg = eng.diag
            for d, (ge, gw_) in eng._glog.pop(i, {}).items():
                for r_, (e, v) in enumerate(zip(ge, gw_)):
                    h = e in true
                    b_ = bisect_left(_GUESS_W_EDGES, v)
                    dg["g_rank_n"][d - 1, r_] += 1
                    dg["g_rank_hit"][d - 1, r_] += h
                    dg["g_w_n"][d - 1, b_] += 1
                    dg["g_w_hit"][d - 1, b_] += h
            for d in range(1, len(logb) + 1):
                gi_, gw_ = ints(lg[2 * d - 2]), lg[2 * d - 1].tolist()
                o = np.argsort(gw_)[::-1]  # by rank: highest weight first
                eng._glog.setdefault(i + d, {})[d] = ([gi_[j] for j in o], [gw_[j] for j in o])
        if P_ is not None:
            tp_ = _lap(P_, "trace_glog", tp_)
        if eng.route_record is not None and eng.decoding:  # F1: the ids a replay will use
            eng.route_record.append([list(r) for r in inds_h])
        for r_ in range(T):
            asked = [(i, e) for e in inds_h[r_]]
            for kk in asked:  # the cache counts what the router asked for (as the PC's update_cache)
                eng.uses[kk] = eng.uses.get(kk, 0) + 1
                eng.lfu.use(kk, kk in eng.cache)
            if tau is None:
                continue
            now, w = list(asked), sc_h[r_]
            drop = policy.skip_drop(now, w, eng.present, tau)
            if drop:
                if sub_h:
                    eng.stats["substituted"] += policy.substitute(i, now, w, drop, sub_h[0], sub_h[1], eng.cache.__contains__)
                else:
                    for j in drop:
                        w[j] = 0.0
                inds_h[r_], sc_h[r_] = [e for _, e in now], policy.renorm(w)
                eng.stats["skipped"] += len(drop)
        if P_ is not None:
            tp_ = _lap(P_, "lfu_uses", tp_)
        need = {(i, e) for r_ in range(T) for e, v in zip(inds_h[r_], sc_h[r_]) if v > 0}
        # bit planes (as the PC): in decoding, experts under plane_theta are read at 3 bits; the prompt is exact
        hot = policy.hot([(i, e) for e in inds_h[0]], sc_h[0], eng.theta) if (T == 1 and eng.planes) else None
        exact = set(need) if hot is None else {kk for kk in need if kk in hot}
        if hot is not None:
            eng.stats["low_uses"] += sum(kk not in hot and (kk in eng.low or not eng.present(kk)) for kk in need)
        if tr:  # C3: the moment this layer asks for its experts (before any demand read is submitted)
            eng.trace[-1].append(time.perf_counter_ns())
        if P_ is not None:
            tp_ = _lap(P_, "need_planes", tp_)
        eng._protect = need  # C9: a read for this layer never evicts the layer's own experts
        eng.settle(need)
        if P_ is not None:
            tp_ = _lap(P_, "settle", tp_)
        for kk in need:  # every read starts now
            if kk not in eng.cache:
                eng.submit(kk, low=hot is not None and kk not in hot)
        if P_ is not None:
            tp_ = _lap(P_, "submit", tp_)
        # this layer's routing is known: its guessed experts that were not picked and whose read has not started
        # (still queued behind other prefetches) are not read at all
        for kk in [q for q in eng.inflight if q[0] == i and q in eng.prefetched and q not in need]:
            fut = eng.inflight[kk][0]
            if hasattr(fut, "drop"):  # GGUF, 3 parts: the queued ones are not read even if another has started
                fut, b = eng.inflight.pop(kk)
                if fut.drop():
                    eng._recycle_or_free(b)
                else:
                    eng.dying.append((fut, b))  # freed by settle() once its started parts have ended
            elif fut.cancel():
                eng._recycle_or_free(eng.inflight.pop(kk)[1])
            else:
                continue
            if eng.rtrace is not None and kk in eng._rev:
                eng._rev[kk][8] = 1  # unpicked guess dropped: its started parts' bytes were still read
            eng.prefetched.discard(kk)
            eng.low.discard(kk)
            eng.stats["prefetch_cancelled"] += 1
        if P_ is not None:
            tp_ = _lap(P_, "cancel", tp_)
        if eng.probation:  # this layer's guesses that were read (or are being read) and not picked: on probation
            eng.stale.update(q for q in eng.prefetched if q[0] == i and q not in need)
        if P_ is not None:
            tp_ = _lap(P_, "probation", tp_)
        # C6 (P20 rung c): layer i+1's guess from the streams after this layer's shared expert and its routed experts
        # that are already resident (original router weights), made after the demand reads have started; the guess
        # on the pre-MoE streams stays the fallback when none is resident. One more sync per layer (the guess's ids)
        pg = (eng.partial_guess and use_guess and T == 1 and not BATCH and eng.decoding and H is not None
              and inj is not None and ahead[0]._hcm is not None and tau is None and not eng.planes)
        late = guess[0] if pg else None
        history = eng.prefetch_history
        if history is not None:
            if T == 1 and eng.decoding and tau is None and eng.do_prefetch:
                # The demand reads above are unconditional. Even on the last layer,
                # teach the filter which guesses were right, including deferred ones.
                history.observe(i, need, eng.stats)
            else:
                history = None
        for d, (gi, gw) in enumerate(guess, 1):
            if pg and d == 1:
                continue  # submitted below, once this layer's resident experts are known
            self._submit_guess(eng, i, d, gi, gw, k, tau, history)
        if P_ is not None:
            tp_ = _lap(P_, "guess_submit", tp_)
        eng.stats["uses"] += len(need)
        out = None
        if self.shared_expert is not None:
            out = mx.sigmoid(self.shared_expert_gate(xf)) * self.shared_expert(xf)
        if T == 1 and not BATCH:
            # Sum in the router's order whatever arrives first: which experts are cached depends on read timing, and
            # bf16 addition is not associative (exact PPL moved 0.4 % between identical runs, E68).
            w = {e: v for e, v in zip(inds_h[0], sc_h[0]) if v > 0}
            order = [(i, e) for e in inds_h[0] if e in w]
            ys = {}
            ready = [kk for kk in order if kk in eng.cache]
            if eng.spec_out and eng.decoding:  # C11 counts, taken before this layer's reads change the cache
                sl = eng.spec_layer.setdefault(i, [0, 0, 0, 0])
                nres = len(order) - len(ready)
                miss = sum(kk[1] not in spec for kk in ready)
                sl[2] += miss
                sl[3] += nres
                eng.stats["spec_res_missed"] += miss
                eng.stats["routed_nonres"] += nres
            for kk in ready:
                x_ = eng.get(kk, need, kk in exact)
                if kk[1] in spec:  # C11: computed during the sync, the same kernel on the same input
                    ys[kk] = w[kk[1]] * spec[kk[1]]
                    eng.stats["spec_used"] += 1
                    eng.spec_layer[i][1] += 1
                else:
                    ys[kk] = w[kk[1]] * x_(xf, eng.gs, eng.I)
            if pg:
                if ready:
                    part = out
                    for kk in ready:  # only the guess's input: the layer's output below is summed as always
                        part = ys[kk] if part is None else part + ys[kk]
                    hp = H.reshape(-1, H.shape[-1])[:1]
                    hp = hp + (part[..., None, :] * inj.reshape(-1, inj.shape[-1])[:1][..., None]).reshape(1, -1)
                    _, gi, gw = ahead[0]._route(ahead[0]._hcm(hp)[0], k)
                    t3 = time.perf_counter()
                    mx.eval(gi, gw)  # the second sync: the GPU computes the resident experts (needed anyway)
                    late = ([int(e) for e in np.array(gi[0])], np.array(gw[0].astype(mx.float32)).tolist())
                    if eng.spec_out:  # C11: the next layer's speculation follows the guess that is read
                        eng._spec_guess[i + 1] = late[0]
                    eng.stats["partial_guess"] += 1
                    eng.stats["partial_guess_s"] += time.perf_counter() - t3  # the sync's wait (also inside host_s)
                    if G:  # guess_log scores at depth 1 the guess that is read: this one, not the pre-MoE one
                        o = np.argsort(late[1])[::-1]
                        eng._glog.setdefault(i + 1, {})[1] = ([late[0][j] for j in o], [late[1][j] for j in o])
                self._submit_guess(eng, i, 1, late[0], late[1], k, tau, history)
            elif eng.early_shared and out is not None and len(ready) < len(order):
                eng.stats["early_shared_calls"] += 1
                mx.async_eval(out, *ys.values())  # A3: overlap shared work with outstanding reads too
            elif ready and len(ready) < len(order):
                mx.async_eval(*ys.values())  # the GPU computes the resident experts while the reads finish
            if eng.overlap_graph and eng.decoding and eng.zc and eng.src is not None and not eng.planes:
                # F12. Only form lazy operations on views of the outstanding reads.
                # No evaluation (including async_eval) of these outputs before get()
                # has joined every read. Do not register any slot before success.
                from pockettitan.gguf_experts import GGUFExpert

                pending = {}
                for kk in order:
                    if kk not in ys and kk in eng.inflight:
                        buf = eng.inflight[kk][1]
                        if type(buf) is ZSlot:
                            expert = GGUFExpert(buf, eng.src.layers[i], eng.packed_prefill)
                            pending[kk] = (buf, w[kk[1]] * expert(xf, eng.gs, eng.I))
                for kk, (buf, value) in pending.items():
                    if eng.inflight[kk][1] is not buf:
                        raise RuntimeError("Expert buffer changed before read completion")
                    eng.get(kk, need, kk in exact)
                    ys[kk] = value
                    eng.stats["overlap_graph_experts"] += 1
            for kk in order:
                if kk not in ys:
                    ys[kk] = w[kk[1]] * eng.get(kk, need, kk in exact)(xf, eng.gs, eng.I)
            for kk in order:
                out = ys[kk] if out is None else out + ys[kk]
        elif T == 1:
            w = {e: v for e, v in zip(inds_h[0], sc_h[0]) if v > 0}
            ready = [kk for kk in need if kk in eng.cache]
            later = [kk for kk in need if kk not in eng.cache]
            for grp in (ready, later):
                if not grp:
                    continue
                y = experts_sum([eng.get(kk, need, kk in exact) for kk in grp], [w[kk[1]] for kk in grp], xf, eng.gs, eng.I)
                out = y if out is None else out + y
                if grp is ready and later:
                    mx.async_eval(out)  # the GPU computes the resident experts while the reads finish
        else:  # prompt: per expert, the rows that chose it
            acc = mx.zeros_like(xf)
            by = {}
            for r_ in range(T):
                for e, v in zip(inds_h[r_], sc_h[r_]):
                    if v > 0:
                        by.setdefault(e, ([], []))
                        by[e][0].append(r_)
                        by[e][1].append(v)
            ri = {e: mx.array(rows) for e, (rows, _) in by.items()}
            if eng.memprof is not None:
                eng.memprof("experts", i, routed=len(by), missing=sum((i, e) not in eng.cache for e in by),
                            inflight=len(eng.inflight), cached=len(eng.cache))

            def rows_out(e):
                expert = eng.get((i, e), need)
                if eng.auto_packed:
                    value = expert(xf[ri[e]], eng.gs, eng.I, extended=True)
                else:
                    value = expert(xf[ri[e]], eng.gs, eng.I)
                return value * mx.array(by[e][1], dtype=xf.dtype)[:, None]
            ys = {e: rows_out(e) for e in by if (i, e) in eng.cache}
            if ys and len(ys) < len(by):
                mx.async_eval(*ys.values())  # the GPU computes the resident experts while the reads finish
            for e in by:  # added in the same order whatever was resident (bf16 addition is not associative)
                acc = acc.at[ri[e]].add(ys[e] if e in ys else rows_out(e))
            out = acc if out is None else out + acc
        if P_ is not None:
            tp_ = _lap(P_, "experts_graph", tp_)
        if T == 1 or multi:
            mx.async_eval(out)  # the GPU computes this layer's experts while Python builds the next layer's graph
            eng._last_out = out  # _recycle waits for it before an expert buffer is given to another read
        if P_ is not None:
            tp_ = _lap(P_, "tail_async_eval", tp_)
        eng.stats["host_s"] += time.perf_counter() - t2
        if tr:
            eng.trace[-1][8] = time.perf_counter_ns()  # the layer's reads waited for, its graph built
            eng.trace[-1].append(round((eng.stats["io_wait_s"] - eng._tr_io0) * 1e9))  # [11]: its I/O wait, ns
        return out.reshape(shp)

    @staticmethod
    def _submit_guess(eng, i, d, gi, gw, k, tau, history=None):
        """Start the reads of layer i+d's guessed experts (ids gi, router weights gw) that are not present."""
        hot_g = policy.hot([(i + d, e) for e in gi], gw, eng.theta) if eng.planes else None
        rank = None
        if eng.classes:  # by rank (highest weight first); the classes from the measured precision (phase 0)
            o = sorted(range(len(gi)), key=lambda j: -gw[j])
            # multi_guess: T rows of k guesses in one list; the rank is the one within the guess's own row (the
            # precision was measured per token), not in the merged list. One row: the position, as before
            seen, rank = {}, []
            for j in o:
                rank.append(seen.get(j // k, 0))
                seen[j // k] = rank[-1] + 1
            gi, gw = [gi[j] for j in o], [gw[j] for j in o]
        for r_, (e, v) in enumerate(zip(gi, gw)):
            kk = (i + d, e)
            cls = None
            if eng.classes:
                cls = prefetch_class(d, rank[r_], v)
                if cls is None:
                    continue
            eng.stale.discard(kk)  # guessed again: not on probation until its layer has routed
            if (tau is None or v >= tau) and (eng.prefetch_tau is None or v >= eng.prefetch_tau) and not eng.present(kk):  # do not prefetch what would be skipped
                if history is not None and d == 1 and history.defer(kk):
                    continue
                eng.stats["prefetch"] += 1
                if cls is not None:
                    eng.stats["prefetch_sure" if cls == 1 else "prefetch_weak"] += 1
                eng.submit(kk, prefetch=True, low=hot_g is not None and kk not in hot_g, prio=cls)


def _leaves(tree, prefix=""):
    if isinstance(tree, dict):
        for k, v in tree.items():
            yield from _leaves(v, f"{prefix}{k}.")
    elif isinstance(tree, (list, tuple)):
        for j, v in enumerate(tree):
            yield from _leaves(v, f"{prefix}{j}.")
    elif isinstance(tree, mx.array):
        yield prefix[:-1], tree
