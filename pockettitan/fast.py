"""Batch-1 decoding of Qwen3-MoE with any memory budget (PyTorch + Triton; CUDA on Windows/Linux).

Memory tiers for the routed experts (pockettitan/tiers.py):
  A  VRAM slots (`vram_gb`)            read by the fused kernel at VRAM speed
  B  pinned host slots (`ram_gb`)      read by the fused kernel over PCIe, zero-copy (no cudaMemcpy)
  C  blob file on disk (experts_pc.bin, pockettitan/pack_pc.py), read into B slots by a thread pool
Resident on the GPU: attention, routers, norms, embeddings, head (MLX 4-bit blobs) and the KV cache.

Decode step. A device table addr[l, e] holds each expert's address (A or B) or 0 (file only). If every expert
is in A or B there is NO host synchronisation inside a token. Otherwise, per layer, the routing (and the next
layer's router applied to the current hidden state, a known predictor: Eliseev & Mazur 2023) is copied to
the host; missing experts are read from the file into B slots, predicted ones for the next layer are read
in the background. Between tokens, frequency scores move hot experts B -> A and cold ones A -> B.

Optional `tau` (Mac E18 rule, midpoint reconstruction): a use whose router weight is < tau and whose expert
is not in VRAM is computed from the top 2 bits of its codes (the kernel masks them; half the PCIe bytes).
"""
import ctypes
import os
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from pockettitan.st_reader import st_open as safe_open  # plain reads: no Windows commit charge

from pockettitan import fused as fz
from pockettitan.kernels import pack_blob, qmv2
from pockettitan.core import policy
from pockettitan.core.blobio import read_expert
from pockettitan.tiers import BlobFile, LazyMinHeap, PinnedSlots
from pockettitan.torch_model import BF, dequant, rms_norm

GS = 64
CFG = {"gate_up": dict(BO=8, BI=512, warps=2, stages=1), "down": dict(BO=8, BI=256, warps=4, stages=1),
       "attn": dict(BO=32, BI=512, warps=8, stages=1), "head": dict(BO=8, BI=512, warps=2, stages=1)}
# Per-shape overrides (out, in, bits) -> config, from `python bench/qmv_tune_next.py` (RTX 4060; E33). Shapes not
# listed use CFG above (tuned on Qwen3-30B-A3B, E24).
SHAPE_CFG = {(12288, 2048, 4): dict(BO=4, BI=512, warps=1, stages=1),   # Qwen3-Next in_proj_qkvz
             (2048, 4096, 4): dict(BO=8, BI=512, warps=2, stages=1),    # linear_attn out_proj / o_proj
             (8192, 2048, 4): dict(BO=4, BI=512, warps=2, stages=1),    # gated q_proj
             (1, 2048, 8): dict(BO=4, BI=256, warps=8, stages=1),       # shared_expert_gate
             (512, 2048, 4): dict(BO=64, BI=1024, warps=4, stages=1),   # shared expert gate/up
             (2048, 512, 4): dict(BO=64, BI=128, warps=4, stages=1)}    # expert / shared down (I = 512)


def shape_cfg(out_f, in_f, bits, default):
    return SHAPE_CFG.get((out_f, in_f, bits), CFG[default])


class Mat:
    """One quantized matrix as a GPU blob (views w, s, b share its memory)."""

    def __init__(self, w, s, b, bits, dev):
        self.blob = pack_blob(w, s, b).to(dev)
        self.out, self.inn, self.bits = s.shape[0], w.shape[1] * 32 // bits, bits
        self.gs = self.inn // s.shape[1]  # group size, from the shapes (64 for most MLX files, 32 for some)
        assert self.gs * s.shape[1] == self.inn and self.gs in (32, 64, 128), (w.shape, s.shape, bits)
        nw = self.out * self.inn * bits // 8
        ns = self.out * (self.inn // self.gs) * 2
        self.w = self.blob[:nw].view(torch.int32).view(self.out, -1)
        self.s = self.blob[nw:nw + ns].view(torch.bfloat16).view(self.out, -1)
        self.b = self.blob[nw + ns:].view(torch.bfloat16).view(self.out, -1)
        self.addr = torch.tensor([self.blob.data_ptr()], dtype=torch.int64, device=dev)

    def mv(self, x, cfg="attn"):
        return qmv2(x, self.addr, self.out, self.inn, self.bits, gs=self.gs,
                    **shape_cfg(self.out, self.inn, self.bits, cfg))[0]

    def weight(self):
        return dequant(self.w, self.s, self.b, self.bits, self.gs)

    def rows(self, ids):
        return dequant(self.w[ids], self.s[ids], self.b[ids], self.bits, self.gs).to(BF)


class DiskRows:
    """The token embedding left on disk (exact): per token one quantized row (codes, scales, biases: ~1.2 KB at
    D=2048) is read on the host into pinned buffers and copied to small device buffers; the graph dequantizes it
    there with the same dequant() as Mat.rows. Frees the table's VRAM (167 MiB on the 80B, 273 MiB on Qwen4)."""

    def __init__(self, path, name, dev):
        from pockettitan.st_reader import SafetensorsReader
        where = SafetensorsReader(path).where
        self.parts, self.files = [], {}
        for x in ("weight", "scales", "biases"):
            fn, off, size, dt, shape = where[f"{name}.{x}"]
            assert dt == ("U32" if x == "weight" else "BF16"), (name, x, dt)  # what Mat and dequant expect
            if fn not in self.files:
                self.files[fn] = open(fn, "rb", buffering=0)
            nb = size // shape[0]
            h = torch.empty(nb, dtype=torch.uint8, pin_memory=str(dev).startswith("cuda"))
            d = torch.empty(nb, dtype=torch.uint8, device=dev)
            self.parts.append((self.files[fn], off, nb, h, d))
        self.vocab = shape[0]
        self.done = torch.cuda.Event() if str(dev).startswith("cuda") else None  # last copy out of the pinned rows
        w, s = self.parts[0][4].view(torch.int32), self.parts[1][4].view(torch.bfloat16)
        q = json.load(open(Path(path) / "config.json"))["quantization"]
        self.bits = (q.get(name) if isinstance(q.get(name), dict) else {}).get("bits", q["bits"])
        self.inn = w.numel() * 32 // self.bits
        self.gs = self.inn // s.numel()  # from the shapes, as Mat does
        assert self.gs * s.numel() == self.inn and self.gs in (32, 64, 128), (self.inn, s.numel())

    def stage(self, tok):
        """Read row `tok` from disk and queue its copy to the device (stream-ordered before the next graph)."""
        tok = int(tok)
        assert 0 <= tok < self.vocab, tok
        if self.done is not None:
            self.done.synchronize()  # the previous token's copies have left the pinned buffers (already, in practice)
        for f, off, nb, h, d in self.parts:
            f.seek(off + tok * nb)
            mv = memoryview(h.numpy())
            got = 0
            while got < nb:
                r = f.readinto(mv[got:])
                if not r:
                    raise OSError("short read in the embedding table")
                got += r
            d.copy_(h, non_blocking=True)
        if self.done is not None:
            self.done.record()

    def staged(self):
        """[D] bf16: the staged row, dequantized on the device (graph-safe: static buffers)."""
        w, s, b = (p[4] for p in self.parts)
        return dequant(w.view(torch.int32)[None], s.view(torch.bfloat16)[None], b.view(torch.bfloat16)[None],
                       self.bits, self.gs).to(BF)[0]

    def rows(self, ids):
        """[T] ids -> [T, D] bf16 on the device, row by row (prefill of the plain Qwen3-MoE path)."""
        out = []
        for t in ids.tolist():
            self.stage(t)
            out.append(self.staged().clone())
        return torch.stack(out)

    def close(self):
        for f in self.files.values():
            f.close()


class FastMoE:
    def __init__(self, path, vram_gb=4.0, ram_gb=8.0, tau=None, max_ctx=2048, direct=True, preload=True,
                 swaps_per_token=8, decay=0.98, threads=8, use_graphs=True, cpu_experts=False,
                 cpu_threads=12, skip_tau=None, prefetch=True, look=1, runahead=0, defer_cap=0, defer_gate=None, plane_theta=None, sub_ranks=0, device="cuda", log=print,
                 embed_disk=True, profile=None):
        self.path, self.dev = Path(path), device
        self.profile = profile  # per-user warm start file (pockettitan/core/warmstart.py), None = off
        self.embed_disk = embed_disk  # token embedding read from disk per token (DiskRows), not kept in VRAM
        c = self.cfg = json.load(open(self.path / "config.json"))
        q = c["quantization"]
        qp = lambda n: q.get(n, {}).get("bits", q["bits"])
        self.L, self.E, self.k = c["num_hidden_layers"], c["num_experts"], c["num_experts_per_tok"]
        self.H, self.KV, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.D, self.I, self.eps = c["hidden_size"], c["moe_intermediate_size"], c["rms_norm_eps"]
        self.tau, self.swaps, self.g = tau, swaps_per_token, 1.0 / decay
        # skip_tau (approximate, E28/E29): a routed use whose expert is on disk only and whose router weight is
        # < skip_tau is dropped (no read) and the remaining weights are renormalized. Needs cpu_experts.
        self.skip_tau = skip_tau
        # sub_ranks (approximate, E60; known: SMoE, BuddyMoE): the slot of a skipped use goes to the best expert already in VRAM/RAM among the
        # router's ranks k+1..sub_ranks, with its own router weight. The cache scores still count the expert that was asked for.
        assert not sub_ranks or cpu_experts, "sub_ranks needs cpu_experts"
        self.do_prefetch = prefetch  # background reads of the next layer's guessed experts
        self.look = look  # prefetch guesses for layers i+1..i+look (look > 1: Qwen3-Next engine only)
        # runahead (E37): when layer i must wait for the disk, run layers i..i+runahead-1 ahead on a fork that
        # uses only the experts already in VRAM/RAM; the experts the fork routes to that are on disk (weight >=
        # skip_tau) are queued for reading. The fork is then undone (residual and recurrent states restored):
        # the output is unchanged, only the order and timing of the reads changes (with plane_theta a speculative
        # read may also leave an expert at 4 bits instead of 3, never less than the rule asks). Needs cpu_experts.
        self.runahead, self.ra_cover, self.ra_dry, self.ra_gpu_only = runahead, -1, False, False
        assert not runahead or cpu_experts, "runahead needs cpu_experts"
        assert skip_tau is None or cpu_experts, "skip_tau needs cpu_experts (routing weights on the host)"
        # defer_cap (approximate, E34): inject-on-arrival. A disk miss (with router weight < defer_gate, if set) is
        # not waited for: its read is queued and decoding goes on; when the bytes arrive, at a later layer j
        # (at most defer_cap layers later; the last layer flushes), the CPU computes w * E(h_i) on the saved
        # input h_i of layer i and adds it to layer j's output. Layers i+1..j do not see it. Needs cpu_experts.
        self.defer_cap, self.defer_gate, self.pending = defer_cap, defer_gate, []
        assert not defer_cap or cpu_experts, "defer_cap needs cpu_experts"
        # plane_theta (approximate, E47): experts are read from disk at 3 bits (top planes of a pc-blob-v2 file,
        # pockettitan/planes.py); a routed use with router weight >= plane_theta gets the exact 4 bits (whole read, or
        # only the missing plane if the 3-bit version is resident). self.low: experts resident or in flight at 3 bits.
        self.theta, self.low = plane_theta, set()
        assert plane_theta is None or (cpu_experts and not defer_cap), "plane_theta needs cpu_experts, no defer_cap"
        t0 = time.time()
        files = {}
        for fn in sorted(self.path.glob("*.safetensors")):
            f = safe_open(str(fn), framework="pt", device="cpu")
            for kk in f.keys():
                if ".switch_mlp." not in kk:
                    files[kk] = f
        get = lambda n: files[n].get_tensor(n)
        mat = lambda n: Mat(get(n + ".weight").view(torch.int32), get(n + ".scales"), get(n + ".biases"), qp(n), device)
        self._load_resident(get, mat)
        del files
        self.resident_gb = torch.cuda.memory_allocated() / 1e9
        from pockettitan.wsmem import lock_and_trim  # before the RAM tier exists: the load's leftovers would add to its peak
        lock_and_trim([], extra_mb=0)

        # ---- expert tiers ----
        lay = json.load(open(self.path / "experts_pc.json"))
        self.GU, self.EB, self.EG = lay["gate_up_bytes"], lay["blob_bytes"], lay.get("group_size", 64)
        self.planes = None
        if lay["format"] == "pc-blob-v2":
            from pockettitan.planes import Planes
            self.planes = Planes(lay)
            direct = direct and self.planes.aligned
        elif lay["format"] != "pc-blob-v1":
            raise RuntimeError(f"experts_pc.bin is in state {lay['format']!r}: finish with python -m pockettitan.planes")
        assert plane_theta is None or self.planes, "plane_theta needs a pc-blob-v2 file: python -m pockettitan.planes <model>"
        direct = direct and self.EB % 4096 == 0  # unbuffered I/O needs sector-aligned sizes and offsets
        self.file = BlobFile(self.path / "experts_pc.bin", direct=direct, threads=threads)
        self.preload = preload
        N = self.L * self.E
        self.nA = min(N, int(vram_gb * 1e9 // self.EB))
        self.nB = min(N - self.nA, int(ram_gb * 1e9 // self.EB))
        self.poolA = torch.empty(max(1, self.nA) * self.EB, dtype=torch.uint8, device=device)
        self.A0, self.A1 = self.poolA.data_ptr(), self.poolA.data_ptr() + self.poolA.numel()
        # CPU mode: the GPU never reads B slots (it reads only A), so B can be ordinary pageable RAM
        self.B = PinnedSlots(self.nB, self.EB, pinned=not cpu_experts) if self.nB else None
        self.stage = torch.empty(self.EB, dtype=torch.uint8, pin_memory=True)  # scratch for A<->B swaps
        self.tails = PinnedSlots(self.k, self.planes.tail, pinned=False) if plane_theta is not None else None
        self.table = torch.zeros(self.L, self.E, dtype=torch.int64, device=device)
        self.tab_h = torch.zeros(self.L, self.E, dtype=torch.int64).pin_memory()  # host mirror, edited by the host
        self.use_graphs, self.graphs, self.ev = use_graphs, {}, torch.cuda.Event()
        self.tok_d = torch.zeros(1, dtype=torch.int64, device=device)
        self.pos_d = torch.zeros(1, dtype=torch.int64, device=device)
        self.ar = torch.arange(max_ctx, device=device)
        self.x_d = torch.zeros(self.D, dtype=BF, device=device)
        self.h_d, self.hN_d = torch.zeros_like(self.x_d), torch.zeros_like(self.x_d)
        self.inds_d = torch.zeros(self.k, dtype=torch.int64, device=device)
        self.sc_d = torch.zeros(self.k, dtype=torch.float32, device=device)
        self.route_h = torch.zeros(self.L, (1 + self.look) * self.k, dtype=torch.int64).pin_memory()
        self.gsc_h = torch.ones(self.L, self.look * self.k, dtype=torch.float32).pin_memory()  # guessed next-layer weights
        assert not sub_ranks or self.k < sub_ranks <= self.E, "sub_ranks must be between k + 1 and the number of experts"
        self.sub_ranks, self.log_d = sub_ranks, torch.zeros_like(self.inds_d)
        if sub_ranks:
            self.subi_h = torch.zeros(sub_ranks - self.k, dtype=torch.int64).pin_memory()
            self.subw_h = torch.zeros(sub_ranks - self.k, dtype=torch.float32).pin_memory()
        self.rbuf = torch.zeros(self.L, 3, self.k, dtype=torch.int64, device=device)
        self.zero_drop = torch.zeros(self.k, dtype=torch.int32, device=device)
        self.cos_d = torch.zeros(1, self.hd // 2, dtype=torch.float32, device=device)
        self.sin_d = torch.zeros_like(self.cos_d)
        self.cpu, self.cpu_threads = cpu_experts, cpu_threads
        if cpu_experts:  # RAM-tier experts computed by the CPU in place (pockettitan/csrc/moe_cpu.c)
            from pockettitan.cpu_ext import load
            self.moe_cpu = load()
            self.h_h = torch.zeros(self.D, dtype=BF).pin_memory()
            self.sc_h = torch.zeros(self.k, dtype=torch.float32).pin_memory()
            self.y_h = torch.zeros(self.D, dtype=torch.float32).pin_memory()
            self.ydef_h = torch.zeros(self.D, dtype=torch.float32)
            self.y_d = torch.zeros(self.D, dtype=torch.float32, device=device)
            self.ya_d = torch.zeros(self.D, dtype=torch.float32, device=device)
            self.cpu_scratch = torch.zeros(self.k * (3 * self.I + self.D) + self.D + 4096, dtype=torch.float32)
            assert self.D // self.EG + 1 + self.k * (self.I // self.EG + 1) <= 4096
            self.cpu_addr = (ctypes.c_int64 * self.k)()
            self.cpu_w = (ctypes.c_float * self.k)()
            from pockettitan.cpu_ext import CbArgs, callback_ptr, cuda_launch_host_func
            self.cb_fn, self.launch_host = callback_ptr(), cuda_launch_host_func()
            self.cb_args = [CbArgs(h=self.h_h.data_ptr(), inds=self.route_h[i].data_ptr(),
                                   tab_row=self.tab_h[i].data_ptr(), sc=self.sc_h.data_ptr(), A0=self.A0, A1=self.A1,
                                   gu_bytes=self.GU, k=self.k, D=self.D, I=self.I, nthreads=cpu_threads,
                                   y=self.y_h.data_ptr(), scratch=self.cpu_scratch.data_ptr(), G=self.EG)
                            for i in range(self.L)]
        self.restrict = False  # draft mode: route only to VRAM-resident experts (see draft_mask())
        self.allowed = torch.zeros(self.L, self.E, dtype=torch.bool, device=device)
        self.max_ctx = max_ctx
        self.extra_d = torch.zeros(self.D, dtype=torch.float32, device=device)  # always-on extra MoE term (shared expert)
        self._alloc_state(max_ctx)
        self.stats = dict(tokens=0, uses=0, hitA=0, hitB=0, missC=0, low=0, pcie_bytes=0, swaps=0, prefetch=0,
                          prefetch_used=0, syncs=0, io_wait_s=0.0, skipped=0, substituted=0,
                          gpu_wait_s=0.0, host_s=0.0, swap_s=0.0, cpu_uses=0, cpu_s=0.0, ra_forks=0, ra_layers=0, ra_reads=0, ra_s=0.0, plane_loads=0, full_loads=0, upgrades=0, low_uses=0, deferred=0, defer_stall_s=0.0, defer_layers=0)
        from pockettitan.core import warmstart
        self.warm = warmstart.load(profile, self.L, self.E) if profile else None
        if profile and log:
            print(f"profile: {profile} ({len(self.warm or {})} experts used before; preloaded first)" if self.warm
                else f"profile: none yet, will be saved to {profile}")
        self._reset_tiers(preload)
        if log:
            print(f"  CPU experts: {'on, ' + str(cpu_threads) + ' threads, B in pageable RAM' if cpu_experts else 'off'}")
            print(f"  loaded in {time.time() - t0:.0f}s: resident {self.resident_gb:.2f} GB VRAM; experts: "
                  f"A {self.nA} slots ({self.nA * self.EB / 1e9:.2f} GB VRAM), B {self.nB} slots "
                  f"({self.nB * self.EB / 1e9:.2f} GB pinned RAM), C {N - self.nA - self.nB} only on disk "
                  f"({'direct I/O' if direct else 'OS cache'})")

    # ------------------------------------------------------------------ model-specific parts (see fast_next.py)
    def _load_resident(self, get, mat):
        c, device = self.cfg, self.dev
        self.embed, self.head = self._embed_table(mat), mat("lm_head")
        self.norm = get("model.norm.weight").to(device)
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            self.layers.append(dict(
                q=mat(p + "self_attn.q_proj"), k=mat(p + "self_attn.k_proj"), v=mat(p + "self_attn.v_proj"),
                o=mat(p + "self_attn.o_proj"), gate=mat(p + "mlp.gate"),
                qn=get(p + "self_attn.q_norm.weight").to(device), kn=get(p + "self_attn.k_norm.weight").to(device),
                ln1=get(p + "input_layernorm.weight").to(device), ln2=get(p + "post_attention_layernorm.weight").to(device)))
        self.inv_freq = (c["rope_theta"] ** (-torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd)).to(device)

    def _alloc_state(self, max_ctx):
        self.kc = torch.zeros(self.L, self.KV, max_ctx, self.hd, dtype=BF, device=self.dev)
        self.vc = torch.zeros_like(self.kc)

    # ------------------------------------------------------------------ tier bookkeeping
    def _reset_tiers(self, preload):
        for fut in [f for f, _ in getattr(self, "inflight", {}).values()] + [u[2] for u in getattr(self, "ups", [])]:
            fut.exception()  # wait; a failed read must not block the reset
        self.ups = []
        self.loc = {}                       # (l, e) -> ("A"|"B", slot)
        self.freeA, self.freeB = list(range(self.nA))[::-1], list(range(self.nB))[::-1]
        self.heapA, self.heapB = LazyMinHeap(), LazyMinHeap()
        self.score, self.t = {}, 0
        self.uses = getattr(self, "uses", {})  # (l, e) -> times the router chose it (dashboard map); kept on reset
        self.low = set()
        self.inflight = {}                  # (l, e) -> (future, B slot)
        self.tab_h.zero_()
        self.pos, self.route_log = 0, []
        if preload:  # fill A then B spread evenly over layers (no usage profile yet), read from the file
            from pockettitan.core.warmstart import order  # the user's most used experts first, if a profile exists
            keys = order(getattr(self, "warm", None), self.L, self.E, self.nA + self.nB)
            futs = []
            for kk in keys:
                tier = "A" if self.freeA else "B"
                s = (self.freeA if tier == "A" else self.freeB).pop()
                if tier == "B":
                    futs.append(self._read_blob(self.B.addr[s], kk))
                self._place(kk, tier, s)
            for f in futs:
                f.result()
            for kk in keys:  # A slots: read via the pinned scratch (sequential; done once)
                tier, s = self.loc[kk]
                if tier == "A":
                    self._read_blob(self.stage.data_ptr(), kk).result()
                    self.poolA[s * self.EB:(s + 1) * self.EB].copy_(self.stage)
            torch.cuda.synchronize()
        self.file.bytes_read = 0

    def _off(self, key):
        return (key[0] * self.E + key[1]) * self.EB

    def _read_blob(self, addr, key, low=False, **kw):
        """Queue the read of one expert into a slot (low: 3-bit planes only); returns the future."""
        return read_expert(self.file, self.planes, addr, key, self.E, self.EB, low, **kw)

    def _upgrade_start(self, keys):
        """Queue the missing plane of 3-bit experts (resident or in flight); finish with _upgrade_end."""
        P = self.planes
        for u in self.ups:  # left by an exception: their buffers are reused below
            u[2].exception()
        self.ups = [(kk, self.tails.addr[j], self.file.submit(self.tails.addr[j], P.tail, self._off(kk) + P.tail_off,
                                                         urgent=True, layer=kk[0])) for j, kk in enumerate(keys)]
        return self.ups

    def _upgrade_end(self, ups):
        """All experts of `ups` are resident by now: make them exact. No GPU work that reads them may be running."""
        t = time.perf_counter()
        for kk, tail, fut in ups:
            fut.result()
            tier, s = self.loc[kk]
            if tier == "B":
                self.planes.upgrade(tail, self.B.addr[s])
            else:
                Av = self.poolA[s * self.EB:(s + 1) * self.EB]
                self.stage.copy_(Av)
                self.planes.upgrade(tail, self.stage.data_ptr())
                Av.copy_(self.stage)
                torch.cuda.current_stream().synchronize()
                self.stats["pcie_bytes"] += 2 * self.EB
            self.low.discard(kk)
            self.stats["upgrades"] += 1
        self.ups = []
        self.stats["io_wait_s"] += time.perf_counter() - t

    def _addr(self, tier, s):
        return self.A0 + s * self.EB if tier == "A" else self.B.addr[s]

    def _place(self, key, tier, s):
        self.loc[key] = (tier, s)
        sc = self.score.get(key, 0.0)
        self.score[key] = sc
        (self.heapA if tier == "A" else self.heapB).push(sc, key)
        self.tab_h[key] = self._addr(tier, s)

    def _remove(self, key):
        tier, s = self.loc.pop(key)
        self.tab_h[key] = 0
        return tier, s

    def _rebuild_heaps(self):
        self.heapA, self.heapB = LazyMinHeap(), LazyMinHeap()
        for kk, (tier, _) in self.loc.items():
            (self.heapA if tier == "A" else self.heapB).push(self.score[kk], kk)

    def _isin(self, tier):
        return lambda kk: self.loc.get(kk, (None,))[0] == tier

    def _take_B_slot(self, protect):
        """A free B slot, evicting the lowest-score B expert outside `protect` if needed (None if impossible)."""
        if self.freeB:
            return self.freeB.pop()
        v = self.heapB.pop_min(self.score, self._isin("B"), protect)
        if v is None:
            return None
        self.low.discard(v)
        return self._remove(v)[1]

    def _fetch_to_B(self, keys, protect, wait, urgent=None, hot=None):
        """Read experts (not in A/B, not in flight) from the file into B slots; with plane_theta, those outside
        `hot` (a set; None: all hot) at 3 bits."""
        protect = set(protect) | {d[0] for d in self.pending}
        for kk in keys:
            if kk in self.loc or kk in self.inflight:
                continue
            s = self._take_B_slot(protect)
            if s is None:
                raise RuntimeError("B tier too small for one layer's experts")
            low = self.theta is not None and hot is not None and kk not in hot
            if low:
                self.low.add(kk)
            if self.theta is not None:
                self.stats["plane_loads" if low else "full_loads"] += 1
            self.inflight[kk] = (self._read_blob(self.B.addr[s], kk, low, urgent=wait if urgent is None else urgent, layer=kk[0]), s)
        if wait:
            t = time.perf_counter()
            for kk in keys:
                if kk in self.inflight:
                    fut, s = self.inflight.pop(kk)
                    fut.result()
                    self._place(kk, "B", s)
            self.stats["io_wait_s"] += time.perf_counter() - t

    def _settle(self):
        """Move finished background reads into the table."""
        for kk in [k for k, (f, _) in self.inflight.items() if f.done()]:
            fut, s = self.inflight.pop(kk)
            fut.result()
            self._place(kk, "B", s)

    # ------------------------------------------------------------------ decode
    def rope(self, x, pos):
        a = pos.float()[:, None] * self.inv_freq[None]
        cos, sin = a.cos(), a.sin()
        xf = x.float()
        h = self.hd // 2
        return torch.cat([xf[..., :h] * cos - xf[..., h:] * sin, xf[..., h:] * cos + xf[..., :h] * sin], -1).to(BF)

    def _route(self, P, h, allowed=None):
        g = torch.softmax(P["gate"].mv(h).float(), -1).to(BF)
        if allowed is not None:  # cache-conditional routing: top-k among allowed experts only
            g = g.masked_fill(~allowed, 0)
        sc, inds = torch.topk(g, self.k)
        sc = (sc.float() / sc.float().sum()).to(BF).float()
        return inds, sc / sc.sum()

    # Each layer is two pieces of GPU work, recorded once as CUDA graphs and replayed (static buffers):
    #   G1[i, S]: (layer 0: embedding) attention over a context bucket of S positions (masked to pos), router of
    #             layer i and next-layer guess; copies the routing to pinned host memory.
    #   G2[i]:    copies row i of the host address table to the device, runs the 8 routed experts with the fused
    #             kernel, adds them to the residual; (last layer: final norm).
    # The host only acts between G1[i] and G2[i] when some experts are on disk.
    def _g1(self, i, S):
        P = self.layers[i]
        last = i + 1 == self.L
        nxt = self.layers[i + 1] if not last else P

        def run():
            if i == 0:
                self.x_d.copy_(self._emb())
                c, s_ = fz.rope_angles(self.pos_d, self.inv_freq)
                self.cos_d.copy_(c)
                self.sin_d.copy_(s_)
            h = fz.norm(self.x_d, P["ln1"], self.eps)
            q, k = fz.qk_rope(P["q"].mv(h).view(self.H, self.hd), P["k"].mv(h).view(self.KV, self.hd), P["qn"],
                              P["kn"], self.cos_d, self.sin_d, self.eps)
            v = P["v"].mv(h).view(self.KV, self.hd)
            self.kc[i].index_copy_(1, self.pos_d, k[:, None])
            self.vc[i].index_copy_(1, self.pos_d, v[:, None])
            o = fz.attend(q, self.kc[i, :, :S], self.vc[i, :, :S], self.pos_d, self.ar[:S], self.hd ** -0.5)
            x, h2, hg = fz.post_attn(self.x_d, P["o"].mv(o), P["ln2"], nxt["ln2"], self.eps)
            self.x_d.copy_(x)
            self.h_d.copy_(h2)
            lg = P["gate"].mv(h2)
            if self.restrict:
                inds, sc = fz.route_masked(lg, self.allowed[i], self.k)
            else:
                inds, sc = fz.route(lg, self.k)
            self.inds_d.copy_(inds)
            self.sc_d.copy_(sc)
            if self.sub_ranks:  # substitutes, as on Qwen3-Next and on the Mac
                self._spares(lg)
            if self.cpu:
                self.h_h.copy_(h2, non_blocking=True)
                self.sc_h.copy_(sc, non_blocking=True)
            if not last:
                guess, gsc = fz.route(nxt["gate"].mv(hg), self.k)
                self.route_h[i, :2 * self.k].copy_(torch.cat([inds, guess]), non_blocking=True)
                self.gsc_h[i, :self.k].copy_(gsc, non_blocking=True)
            else:
                self.route_h[i, :self.k].copy_(inds, non_blocking=True)
        return run

    def _g2(self, i):
        def run():
            self.table[i].copy_(self.tab_h[i], non_blocking=True)
            inds, sc, h = self.inds_d, self.sc_d, self.h_d
            addr = self.table[i, inds]
            inA = (addr >= self.A0) & (addr < self.A1)
            if self.tau is not None:
                drop = torch.where((sc < self.tau) & ~inA, 2, 0).to(torch.int32)
            else:
                drop = self.zero_drop
            gu = qmv2(h, addr, 2 * self.I, self.D, 4, drop, gs=self.EG, **shape_cfg(2 * self.I, self.D, 4, "gate_up"))
            y = qmv2(fz.swiglu(gu, self.I), addr, self.D, self.I, 4, drop, aoff=self.GU, gs=self.EG,
                     **shape_cfg(self.D, self.I, 4, "down"))
            x = fz.add_residual(self.x_d, fz.weighted_sum(y, sc) + self.extra_d)
            self.x_d.copy_(x)
            self.rbuf[i].copy_(torch.stack([inds, inA.long(), drop.long()]))
            if i == self.L - 1:
                self.hN_d.copy_(fz.norm(x, self.norm, self.eps))
        return run

    def _g2a(self, i):
        """CPU mode, GPU part: the VRAM-resident routed experts only (others have address 0 -> skipped)."""
        def run():
            self.table[i].copy_(self.tab_h[i], non_blocking=True)
            inds, sc, h = self.inds_d, self.sc_d, self.h_d
            addr = self.table[i, inds]
            inA = (addr >= self.A0) & (addr < self.A1)
            ga = torch.where(inA, addr, 0)
            gu = qmv2(h, ga, 2 * self.I, self.D, 4, self.zero_drop, gs=self.EG, **shape_cfg(2 * self.I, self.D, 4, "gate_up"))
            y = qmv2(fz.swiglu(gu, self.I), ga, self.D, self.I, 4, self.zero_drop, aoff=self.GU, gs=self.EG,
                     **shape_cfg(self.D, self.I, 4, "down"))
            self.ya_d.copy_(fz.weighted_sum(y, sc) + self.extra_d)
            self.rbuf[i].copy_(torch.stack([self.log_d if self.sub_ranks else inds, inA.long(), torch.zeros_like(inds)]))
        return run

    def _g2b(self, i):
        """CPU mode: add the CPU experts' sum (pinned host buffer) and the GPU part to the residual."""
        def run():
            self.y_d.copy_(self.y_h, non_blocking=True)
            x = fz.add_residual(self.x_d, self.ya_d + self.y_d)
            self.x_d.copy_(x)
            if i == self.L - 1:
                self.hN_d.copy_(fz.norm(x, self.norm, self.eps))
        return run

    def _cpu_layer(self, now):
        """Compute the routed experts of this layer that sit in pinned RAM (tier B) on the CPU -> self.y_h."""
        sc = self.sc_h.tolist()
        n = 0
        for j, kk in enumerate(now):
            t = self.loc.get(kk)
            if t is not None and t[0] == "B":
                self.cpu_addr[n] = self.B.addr[t[1]]
                self.cpu_w[n] = sc[j]
                n += 1
        rc = self.moe_cpu(self.h_h.data_ptr(), self.cpu_addr, self.cpu_w, n, self.D, self.I, self.GU,
                          self.y_h.data_ptr(), self.cpu_scratch.data_ptr(), self.cpu_threads, self.EG)
        assert rc == 0

    def _snap_states(self, layers):
        """Copies of the per-layer recurrent state the fork would overwrite (none for plain attention: its KV
        slot at this position is rewritten by the real pass)."""
        return []

    def _restore_states(self, snap):
        for dst, src in snap:
            dst.copy_(src)

    def _fork_moe(self, j, nowj):
        """MoE of layer j on the fork: resident experts only (VRAM tier on the GPU, RAM tier on the CPU),
        router weights renormalized over them."""
        sc = self.sc_h.tolist()
        sc = [v if kk in self.loc and (not self.ra_gpu_only or self.loc[kk][0] == "A") else 0.0 for v, kk in zip(sc, nowj)]
        tot = sum(sc) or 1.0
        self.sc_h.copy_(torch.tensor([v / tot for v in sc], dtype=torch.float32))
        self.sc_d.copy_(self.sc_h, non_blocking=True)
        self._graph(("g2a", j), self._g2a(j))()
        if self.ra_gpu_only:  # cheaper fork: the RAM-tier experts are dropped too (VRAM tier only)
            self.y_h.zero_()
        else:
            self._cpu_layer(nowj)
        self._graph(("g2b", j), self._g2b(j))()

    def _spares(self, lg):
        """sub_ranks, inside the g1 graphs: the router's ranks k+1..sub_ranks, on the top-k's normalized scale, for the host."""
        v, ix = torch.topk(torch.softmax(lg.float(), -1), self.sub_ranks)
        self.subi_h.copy_(ix[self.k:], non_blocking=True)
        self.subw_h.copy_(v[self.k:] / v[:self.k].sum(), non_blocking=True)
        self.log_d.copy_(self.inds_d)

    def _substitute(self, i, now, sc, drop):
        """Give the dropped slots of layer i (heaviest first) to the best resident spares; updates now and sc in place."""
        n = policy.substitute(i, now, sc, drop, self.subi_h.tolist(), self.subw_h.tolist(), self.loc.__contains__)
        if n:
            self.inds_d.copy_(torch.tensor([e for _, e in now]))
            self.stats["substituted"] += n

    def _hot(self, keys, w):
        """Keys whose router weight asks for 4 bits (None without plane_theta: all of them)."""
        return policy.hot(keys, w, self.theta)

    def _fork(self, i, S, now):
        """Runahead from layer i (its attention and routing done, its demand reads in flight)."""
        t = time.perf_counter()
        d = min(self.runahead, self.L - 1 - i)
        keep = [b.clone() for b in (self.x_d, self.sc_h, self.sc_d, self.inds_d, self.log_d, self.h_d, self.h_h, self.extra_d)]
        snap = self._snap_states(range(i + 1, i + d + 1))
        self._fork_moe(i, now)
        for j in range(i + 1, i + d + 1):
            self._graph(("g1", j, S), self._g1(j, S))()
            self.ev.record()
            self.ev.synchronize()
            nowj = [(j, e) for e in self.route_h[j, :self.k].tolist()]
            sc = self.sc_h.tolist()
            tau = self.skip_tau or 0.0
            reads = [kk for v, kk in zip(sc, nowj) if kk not in self.loc and kk not in self.inflight and v >= tau]
            if not self.ra_dry:  # ra_dry (test only): run the fork but do not read anything
                self._fetch_to_B(reads, set(nowj) | set(now), wait=False, hot=self._hot(nowj, sc))
            self.stats["ra_reads"] += len(reads)
            self.stats["ra_layers"] += 1
            if j < i + d:
                self._fork_moe(j, nowj)
        torch.cuda.current_stream().synchronize()
        for dst, src in zip((self.x_d, self.sc_h, self.sc_d, self.inds_d, self.log_d, self.h_d, self.h_h, self.extra_d), keep):
            dst.copy_(src)
        self._restore_states(snap)
        self.ra_cover = i + d
        self.stats["ra_forks"] += 1
        self.stats["ra_s"] += time.perf_counter() - t

    def _inject(self, i):
        """Add the deferred contributions whose bytes have arrived (or are due at this layer) to self.y_h."""
        self._settle()
        keep = []
        for kk, w, h, due, i0 in self.pending:
            if i0 >= i or (kk in self.inflight and due > i):
                keep.append((kk, w, h, due, i0))
                continue
            if kk in self.inflight:
                t = time.perf_counter()
                self._fetch_to_B([kk], {kk}, wait=True)
                self.stats["defer_stall_s"] += time.perf_counter() - t
            self.cpu_addr[0] = self.B.addr[self.loc[kk][1]]
            self.cpu_w[0] = w
            rc = self.moe_cpu(h.data_ptr(), self.cpu_addr, self.cpu_w, 1, self.D, self.I, self.GU,
                              self.ydef_h.data_ptr(), self.cpu_scratch.data_ptr(), self.cpu_threads, self.EG)
            assert rc == 0
            self.y_h += self.ydef_h
            self.stats["defer_layers"] += i - i0
        self.pending = keep

    def _token(self, S):
        """CPU mode with every expert in VRAM or RAM: the whole token as one graph; the CPU experts of each
        layer run as a host node (cudaLaunchHostFunc) between the GPU part and the residual update."""
        def run():
            st = torch.cuda.current_stream().cuda_stream
            for i in range(self.L):
                self._g1(i, S)()
                self._g2a(i)()
                rc = self.launch_host(st, self.cb_fn, ctypes.addressof(self.cb_args[i]))
                assert rc == 0, rc
                self._g2b(i)()
        return run

    def _graph(self, key, fn):
        if not self.use_graphs:
            return fn
        g = self.graphs.get(key)
        if g is None:
            save = self.x_d.clone()
            # one warm-up stream for all captures (each new stream costs a cuBLAS workspace), and, unless
            # MOE_SHARED_POOL=0, one memory pool shared by all graphs (each private pool keeps its own
            # temporaries: ~0.7 GiB for 240 graphs; docs/OVERHEAD_AUDIT.md F1/F2). Sharing is safe because
            # graphs replay one at a time and no tensor allocated inside one graph is read by another.
            if getattr(self, "_wst", None) is None:
                self._wst = torch.cuda.Stream()
                self._gpool = None
            st = self._wst
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                fn()  # warm-up (compiles kernels); its effect on the residual is undone below
            torch.cuda.current_stream().wait_stream(st)
            self.x_d.copy_(save)
            del save
            g = torch.cuda.CUDAGraph()
            shared = os.environ.get("MOE_SHARED_POOL", "1") != "0"
            with torch.cuda.graph(g, pool=self._gpool if shared else None):
                fn()
            if shared and self._gpool is None:
                self._gpool = g.pool()
            self.graphs[key] = g
            torch.cuda.empty_cache()  # return warm-up/clone blocks (F2/F3)
        return g.replay

    def draft_mask(self):
        """Refresh the per-layer mask of VRAM-resident experts used by draft mode."""
        t = self.tab_h.to(self.dev)
        a = (t >= self.A0) & (t < self.A1)
        few = a.sum(1, keepdim=True) < self.k  # layers with < k experts in VRAM may also use RAM-resident ones
        self.allowed.copy_(torch.where(few, t != 0, a))

    @torch.no_grad()
    def step(self, tok):
        """Decode one token at position self.pos; returns the final normed hidden state [D] (bf16, a static
        buffer: overwritten by the next step)."""
        p = self.pos
        assert p < self.max_ctx, "context full"
        if tok is not None:
            self.tok_d.fill_(tok)
        if isinstance(self.embed, DiskRows):
            self.embed.stage(int(self.tok_d) if tok is None else tok)
        self.pos_d.fill_(p)
        S = min(self.max_ctx, max(256, 1 << p.bit_length()))
        if self.cpu and self.use_graphs and len(self.loc) == self.L * self.E and not self.low and not self.restrict:
            self._graph(("tok", S), self._token(S))()
            self.pos += 1
            self.route_log.append(self.rbuf.clone())
            return self.hN_d
        sync = (len(self.loc) < self.L * self.E or self.cpu) and not self.restrict
        self.ra_cover = -1
        for i in range(self.L):
            self._graph(("g1", i, S), self._g1(i, S))()
            if sync:
                self.ev.record()
                t0 = time.perf_counter()
                self.ev.synchronize()
                t1 = time.perf_counter()
                self.stats["gpu_wait_s"] += t1 - t0
                self.stats["syncs"] += 1
                hi = self.route_h[i].tolist()
                now = [(i, e) for e in hi[:self.k]]
                ahead, gw = [], self.gsc_h[i].tolist()
                for dd in range(1, self.look + 1):
                    if i + dd < self.L:
                        ahead += [(i + dd, e, gw[(dd - 1) * self.k + j]) for j, e in enumerate(hi[dd * self.k:(dd + 1) * self.k])]
                gsc_ahead = [x[2] for x in ahead]
                ahead = [(l, e) for l, e, _ in ahead]
                self._settle()
                self.stats["prefetch_used"] += sum(kk in self.inflight for kk in now)
                need = now
                hot, hot_ahead, ups = None, None, []
                if self.theta is not None:  # raw router weights (before the skip rule renormalizes)
                    hot, hot_ahead = self._hot(now, self.sc_h.tolist()), self._hot(ahead, gsc_ahead)
                if self.skip_tau is not None:
                    sc = self.sc_h.tolist()
                    drop = policy.skip_drop(now, sc, lambda kk: kk in self.loc or kk in self.inflight, self.skip_tau)
                    if drop:
                        if self.sub_ranks:
                            self._substitute(i, now, sc, drop)
                        else:
                            for j in drop:
                                sc[j] = 0.0
                        self.sc_h.copy_(torch.tensor(policy.renorm(sc), dtype=torch.float32))
                        self.sc_d.copy_(self.sc_h)  # blocking: a runahead fork may overwrite sc_h right after
                        need = [kk for j, kk in enumerate(now) if j not in drop]
                        self.stats["skipped"] += len(drop)
                if self.defer_cap:
                    scl = self.sc_h.tolist()
                    dk = [kk for j, kk in enumerate(now) if kk in need and kk not in self.loc and kk not in self.inflight
                          and (self.defer_gate is None or scl[j] < self.defer_gate)] if i + 1 < self.L else []
                    if dk:
                        self._fetch_to_B(dk, set(now) | set(ahead), wait=False, urgent=True)
                        hsave = self.h_h.clone()
                        for kk in dk:
                            self.pending.append((kk, scl[now.index(kk)], hsave, min(i + self.defer_cap, self.L - 1), i))
                        need = [kk for kk in need if kk not in dk]
                        self.stats["deferred"] += len(dk)
                self.stats["missC"] += sum(kk not in self.loc and kk not in self.inflight for kk in need)
                if hot is not None:
                    up = [kk for kk in need if kk in hot and kk in self.low]
                    self.stats["low_uses"] += sum(kk not in hot and (kk in self.low or (kk not in self.loc and kk not in self.inflight)) for kk in need)
                    ups = self._upgrade_start(up)
                if self.runahead and i + 1 < self.L and i >= self.ra_cover:
                    miss_now = [kk for kk in need if kk not in self.loc and kk not in self.inflight]
                    if miss_now:  # start the demand reads, then look ahead while they are on the way
                        self._fetch_to_B(miss_now, set(now) | set(ahead), wait=False, urgent=True, hot=hot)
                        self._fork(i, S, now)
                early = self.file.sched > 0  # priority I/O queue: issue next-layer guesses before the wait (P2)
                if not early:
                    self._fetch_to_B(need, set(now) | set(ahead), wait=True, hot=hot)
                if self.skip_tau is not None:  # do not prefetch what would be skipped anyway
                    ahead = [kk for j, kk in enumerate(ahead) if gsc_ahead[j] >= self.skip_tau]
                todo = [kk for kk in ahead if kk not in self.loc and kk not in self.inflight] if self.do_prefetch else []
                self.stats["prefetch"] += len(todo)
                if early:
                    self._fetch_to_B(need, set(now) | set(ahead), wait=False, urgent=True, hot=hot)
                    self._fetch_to_B(todo, set(now) | set(ahead), wait=False, hot=hot_ahead)
                    self._fetch_to_B(need, set(now) | set(ahead), wait=True, hot=hot)
                else:
                    self._fetch_to_B(todo, set(now) | set(ahead), wait=False, hot=hot_ahead)
                if ups:
                    self._upgrade_end(ups)
                self.stats["host_s"] += time.perf_counter() - t1
                if self.cpu:
                    self._graph(("g2a", i), self._g2a(i))()  # GPU experts run while the CPU computes its own
                    t2 = time.perf_counter()
                    self._cpu_layer(now)
                    if self.pending:
                        self._inject(i)
                    self.stats["cpu_s"] += time.perf_counter() - t2
                    self._graph(("g2b", i), self._g2b(i))()
                    continue
            self._graph(("g2", i), self._g2(i))()
        self.pos += 1
        self.route_log.append(self.rbuf.clone())  # [L, 3, k]
        return self.hN_d

    def logits(self, h):
        return qmv2(h, self.head.addr, self.head.out, self.head.inn, self.head.bits, gs=self.head.gs, **CFG["head"])[0].float()

    # ------------------------------------------------------------------ between tokens
    TRIM_AFTER_TOKENS = 64  # warm-up: graphs captured, kernel images loaded

    def auto_trim(self):
        """Trim now, and once more after TRIM_AFTER_TOKENS decoded tokens (update_cache). Measured on the 80B at 8 GiB
        total: RSS -0.7 GB after loading, -0.8 GB after the first answer; the freed RAM went to the expert cache
        (ram 4.0 -> 5.2 GB): 2.54 -> 2.96 tok/s. POCKETTITAN_TRIM=0 turns it off; a no-op outside Windows."""
        self._trim_at = self.t + self.TRIM_AFTER_TOKENS
        return self.trim_memory()

    def trim_memory(self):
        """After warm-up (graphs captured, kernels loaded): lock the RAM tier and give back the pages touched only once
        (pockettitan/wsmem.py). Exact: no data changes, only which pages stay resident."""
        from pockettitan.wsmem import lock_and_trim
        regs = [(t.data_ptr(), t.numel()) for t in self.B.chunks] if self.B is not None and self.cpu else []
        r = lock_and_trim(regs)
        self.stats_trim = r
        return r

    @torch.no_grad()
    def update_cache(self):
        """Account the routing of the tokens decoded since the last call; promote hot B experts to A
        (swapping with the coldest A expert) at most `swaps_per_token` times per token."""
        live = getattr(self, "_live", False)
        if live is False:  # the dashboard's live file (pockettitan/telemetry.py), created on the first token
            try:
                from pockettitan import telemetry
                live = telemetry.attach(self, self.path.name)
            except Exception:  # noqa: BLE001  never a reason to stop the engine
                live = None
            self._live = live
        if live:
            live.tick()
        if not self.route_log:
            return
        if getattr(self, "_trim_at", None) is not None and self.t >= self._trim_at:
            self._trim_at = None
            self.trim_memory()
        torch.cuda.current_stream().synchronize()  # no graph may be reading the host table while it changes
        R = torch.stack(self.route_log).cpu()
        self.route_log.clear()
        self._settle()
        for r in R:
            self.t += 1
            inc = self.g ** self.t
            if inc > 1e150:   # would overflow (~35k tokens at decay 0.98): rescale every score, order unchanged
                self.score = {kk: v / inc for kk, v in self.score.items()}
                self.t, inc = 0, 1.0
                self._rebuild_heaps()
            elif len(self.heapA.h) + len(self.heapB.h) > 4 * len(self.loc) + 10_000:  # drop stale entries (~11 MB less on the 80B; a rebuild every ~40 tokens costs ~0.5 ms)
                self._rebuild_heaps()
            st = self.stats
            st["tokens"] += 1
            if getattr(self, "phase", "decode") == "prefill":  # the dashboard tells reading the prompt from writing
                st["prompt_tokens"] = st.get("prompt_tokens", 0) + 1
            usedB = []
            for l in range(self.L):
                for e, inA, d in zip(r[l, 0].tolist(), r[l, 1].tolist(), r[l, 2].tolist()):
                    kk = (l, e)
                    st["uses"] += 1
                    self.uses[kk] = self.uses.get(kk, 0) + 1
                    st["low"] += int(d > 0)
                    if inA:
                        st["hitA"] += 1
                    else:
                        st["hitB"] += 1
                        st["cpu_uses"] += int(self.cpu)
                        if not self.cpu:
                            st["pcie_bytes"] += self.EB  # nibble-packed codes: masking bits does not skip bytes
                    self.score[kk] = self.score.get(kk, 0.0) + inc
                    tier = self.loc.get(kk, (None,))[0]
                    if tier is not None:
                        (self.heapA if tier == "A" else self.heapB).push(self.score[kk], kk)
                    if tier == "B":
                        usedB.append(kk)
            usedB = sorted(set(usedB), key=lambda kk: -self.score[kk])[: self.swaps]
            for kk in usedB:
                if self.nA == 0:
                    break
                if self.freeA:
                    sA = self.freeA.pop()
                    _, sB = self._remove(kk)
                    self.poolA[sA * self.EB:(sA + 1) * self.EB].copy_(self.B.view(sB), non_blocking=True)
                    torch.cuda.current_stream().synchronize()
                    self.freeB.append(sB)
                    self._place(kk, "A", sA)
                    st["pcie_bytes"] += self.EB
                    continue
                v = self.heapA.peek_min(self.score, self._isin("A"))
                if v is None or self.score[v] >= self.score[kk]:
                    break
                _, sA = self._remove(v)
                _, sB = self._remove(kk)
                Av = self.poolA[sA * self.EB:(sA + 1) * self.EB]
                t_sw = time.perf_counter()
                self.stage.copy_(Av, non_blocking=True)        # victim A -> pinned scratch (stream-ordered)
                Av.copy_(self.B.view(sB))                      # hot B -> A (after the line above on the stream)
                torch.cuda.current_stream().synchronize()      # one wait for both copies
                self.B.view(sB).copy_(self.stage)              # victim -> freed B slot
                st["swap_s"] += time.perf_counter() - t_sw
                self._place(kk, "A", sA)
                self._place(v, "B", sB)
                st["swaps"] += 1
                st["pcie_bytes"] += 2 * self.EB

    def reset(self):
        """New sequence; expert tiers are kept."""
        self.pos = 0
        self.route_log.clear()

    # the state after a prompt's first n tokens, saved to disk between sessions (pockettitan/promptstore.py)
    def _prefix(self, n):
        assert self.pos == n, "the engine must hold exactly the saved tokens"
        return dict(pos=n, kc=self.kc[:, :, :n].cpu(), vc=self.vc[:, :, :n].cpu())

    def _load_prefix(self, d):
        self.reset()
        n = d["pos"]
        self.kc[:, :, :n].copy_(d["kc"])
        self.vc[:, :, :n].copy_(d["vc"])
        self.pos = n

    def prefix_bytes(self, n):
        return 2 * self.kc[:, :, :1].numel() * self.kc.element_size() * n

    def save_prefix(self, f, n):
        torch.save(self._prefix(n), f)

    def load_prefix(self, f, n):
        d = torch.load(f, map_location="cpu")
        if d["pos"] != n or n >= self.kc.shape[2]:
            return False
        self._load_prefix(d)
        return True

    def _embed_table(self, mat):
        return DiskRows(self.path, "model.embed_tokens", self.dev) if self.embed_disk else mat("model.embed_tokens")

    def _emb(self):
        """[D] embedding of self.tok_d, inside the first graph."""
        return self.embed.staged() if isinstance(self.embed, DiskRows) else self.embed.rows(self.tok_d)[0]

    def save_profile(self):
        if self.profile:
            from pockettitan.core.warmstart import save
            save(self.profile, self.uses, self.L, self.E)

    def close(self):
        self.save_profile()
        if isinstance(getattr(self, "embed", None), DiskRows):
            self.embed.close()
        if getattr(self, "_live", None):
            self._live.close()
        for fut in [f for f, _ in self.inflight.values()] + [u[2] for u in self.ups]:
            fut.exception()
        self.file.close()

    def reset_all(self):
        """New sequence and expert tiers back to the initial (preloaded) state: every repeat starts alike."""
        self.reset()
        self._reset_tiers(self.preload)

    # ------------------------------------------------------------------ prefill (batched, exact)
    def _blob(self, key):
        """GPU copy (or view) of an expert blob, from whichever tier holds it."""
        if key in self.inflight:
            self._fetch_to_B([key], {key}, wait=True)
        if key in self.low:  # exact prefill
            self._upgrade_end(self._upgrade_start([key]))
        tier, s = self.loc.get(key, (None, None))
        if tier == "A":
            return self.poolA[s * self.EB:(s + 1) * self.EB]
        if tier == "B":
            return self.B.view(s).to(self.dev, non_blocking=True)
        if self.freeB:  # admit into a free B slot (no eviction during prefill)
            self._fetch_to_B([key], {key}, wait=True)
            return self._blob(key)
        self._read_blob(self.stage.data_ptr(), key).result()
        out = self.stage.to(self.dev)
        torch.cuda.current_stream().synchronize()  # stage is reused
        return out

    @torch.no_grad()
    def prefill(self, ids):
        """Exact prefill of a prompt (list of ids) into the KV cache from self.pos; returns the final normed
        hidden state of the last position. Same numerics as torch_model.Qwen3MoE.hidden."""
        T, p0 = len(ids), self.pos
        x = self.embed.rows(torch.tensor(ids, device=self.dev))
        pos = torch.arange(p0, p0 + T, device=self.dev)
        for i, P in enumerate(self.layers):
            h = rms_norm(x, P["ln1"], self.eps)
            q = rms_norm((h.float() @ P["q"].weight().T).to(BF).view(T, self.H, self.hd), P["qn"], self.eps).transpose(0, 1)
            k = rms_norm((h.float() @ P["k"].weight().T).to(BF).view(T, self.KV, self.hd), P["kn"], self.eps).transpose(0, 1)
            v = (h.float() @ P["v"].weight().T).to(BF).view(T, self.KV, self.hd).transpose(0, 1)
            q, k = self.rope(q, pos), self.rope(k, pos)
            self.kc[i, :, p0:p0 + T], self.vc[i, :, p0:p0 + T] = k, v
            S = p0 + T
            m = torch.ones(T, S, dtype=torch.bool, device=self.dev).tril(p0)
            o = F.scaled_dot_product_attention(q[None], self.kc[i, None, :, :S], self.vc[i, None, :, :S], attn_mask=m,
                                               enable_gqa=True)[0]
            x = x + (o.transpose(0, 1).reshape(T, -1).float() @ P["o"].weight().T).to(BF)
            h = rms_norm(x, P["ln2"], self.eps)
            g = torch.softmax((h.float() @ P["gate"].weight().T).to(BF).float(), -1).to(BF)
            sc, inds = torch.topk(g, self.k, dim=-1)
            sc = (sc.float() / sc.float().sum(-1, keepdim=True)).to(BF).float()
            wts = (sc / sc.sum(-1, keepdim=True)).to(BF)
            y = torch.zeros(T, self.D, dtype=torch.float32, device=self.dev)
            for e in torch.unique(inds).tolist():
                rows, slot = torch.nonzero(inds == e, as_tuple=True)
                W = self._expert_weights(self._blob((i, e)))
                gu = (h[rows].float() @ W[0].T).to(BF)
                act = F.silu(gu[:, :self.I]) * gu[:, self.I:]
                out = (act.float() @ W[1].T).to(BF)
                y.index_add_(0, rows, (out * wts[rows, slot, None]).float())
            x = x + y.to(BF)
        self.pos += T
        return rms_norm(x[-1], self.norm, self.eps)

    def _expert_weights(self, blob):
        res = []
        for off, (o, i) in ((0, (2 * self.I, self.D)), (self.GU, (self.D, self.I))):
            nw, ns = o * i // 2, o * (i // self.EG) * 2
            b = blob[off:off + nw + 2 * ns]
            res.append(dequant(b[:nw].view(torch.int32).view(o, -1), b[nw:nw + ns].view(BF).view(o, -1),
                               b[nw + ns:].view(BF).view(o, -1), 4, self.EG))
        return res
