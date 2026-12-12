"""Routed experts read straight from a GGUF file (M4: DASLab GSQ-RCO blocks, unmodified), for MacEngine.

GGUFExperts maps every layer's ffn_{gate,up,down}_exps tensors (shape [in, out, 256]: one expert = one contiguous
slice of n_bytes / 256) to file offsets and block types. An expert is read as 3 parallel reads (gate, up, down; ~390 KB
each at IQ3_S, M0: ~1.4 GB/s from queue depth 4) into one buffer, and computed with pockettitan.gguf_kernels (Metal
matvec on the raw blocks, no requantization).

    eng = MacEngine("models/Qwen4-35B-A3B-4bit-text", gguf="models/.../Qwen4-...-IQ3_XXS-00001-of-00002.gguf")
uses the MLX checkpoint for everything but the routed experts ("only the DASLab experts").
"""
import os
import re

import mlx.core as mx
import mlx.nn as nn

from pockettitan import gguf_kernels as gk

_EXP = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
SINGLE_JOIN = os.environ.get("PT_SINGLE_JOIN") == "1"


class MultiFuture:
    """Several reader futures seen as one (the interface MacEngine uses on a read)."""

    def __init__(self, futs, again=None):
        self.futs, self.again = futs, again  # again(j, now=False): queue part j once more (now: as a demand read)

    def _again(self, j, *a):
        f = self.again(j, *a)
        buf = getattr(self.futs[j], "buf", None)  # B1: the new part holds the read's buffer as the old one did
        if buf is not None:
            f.buf = buf
        return f

    def _settle_all(self):
        """Until every part has ended (B1: a failed part must not let the caller free the buffer while another part
        still writes into it)."""
        from concurrent.futures import CancelledError
        for f in self.futs:
            try:
                f.exception()
            except CancelledError:
                pass

    def _single_join(self):
        """Join each writer once. Preserve the first failure in part order, even on cancellation."""
        from concurrent.futures import CancelledError
        first = None
        for f in self.futs:
            try:
                error = f.exception()
            except CancelledError:
                error = CancelledError()
            # The other parts can still be writing to the same buffer after a failure.
            if first is None:
                first = error
        return first

    def result(self):
        if SINGLE_JOIN:
            error = self._single_join()
            if error is not None:
                raise error
            return
        self._settle_all()
        for f in self.futs:
            f.result()

    def exception(self):
        if SINGLE_JOIN:
            return self._single_join()
        self._settle_all()
        from concurrent.futures import CancelledError
        for f in self.futs:
            if f.cancelled():
                return CancelledError()
            e = f.exception()
            if e is not None:
                return e
        return None

    def done(self):
        return all(f.done() for f in self.futs)

    def running(self):
        return any(f.running() for f in self.futs)

    def cancel(self):
        """All the parts or none. A part that has started cannot be cancelled: the parts cancelled before it are
        queued again, so the read still completes (a half-cancelled read would raise CancelledError in result())."""
        for j, f in enumerate(self.futs):
            if not f.cancel():
                if j and self.again is None:
                    raise RuntimeError("read cancelled in part")
                for i in range(j):
                    self.futs[i] = self._again(i)
                return False
        return True

    def promote(self):
        """The read is needed now: its parts still queued are queued again as demand reads (same buffer); the parts
        running or done stay. -> how many were queued (all of them: no byte was read by the guess)."""
        n = 0
        for j, f in enumerate(self.futs):
            if f.cancel():
                self.futs[j] = self._again(j, True)
                n += 1
        return n

    def drop(self):
        """The read is not needed: its parts still queued are not read. -> True if none had started (the buffer is
        free now); False: free it once done() (a part is running, or was read)."""
        return sum(f.cancel() for f in self.futs) == len(self.futs)

    def wait(self):
        """Until no part is running (after drop(): result() would raise CancelledError)."""
        for f in self.futs:
            if not f.cancelled():
                f.exception()


class GGUFExperts:
    def __init__(self, path, num_layers):
        from pockettitan import gguf_index
        self.path = str(path)
        r = gguf_index.read(self.path)
        parts = {}
        for t in r.tensors:
            m = _EXP.match(t.name)
            if m and int(m[1]) < num_layers:
                E = int(t.shape[2])
                parts.setdefault(int(m[1]), {})[m[2]] = dict(kind=t.tensor_type.name, off=int(t.data_offset),
                                                              nb=int(t.n_bytes) // E, inn=int(t.shape[0]),
                                                              out=int(t.shape[1]), E=E)
        if sorted(parts) != list(range(num_layers)):
            raise ValueError(f"{path}: expert tensors missing for layers {sorted(set(range(num_layers)) - set(parts))}")
        self.layers = [parts[i] for i in range(num_layers)]
        for i, p in enumerate(self.layers):
            for x in ("gate", "up", "down"):
                if p[x]["kind"] not in gk.BLOCK_BYTES:
                    raise NotImplementedError(f"layer {i} {x}: block type {p[x]['kind']} has no kernel yet")
        self.L, self.E = num_layers, self.layers[0]["gate"]["E"]
        self.inter, self.hidden = self.layers[0]["gate"]["out"], self.layers[0]["gate"]["inn"]
        self.sizes = [p["gate"]["nb"] + p["up"]["nb"] + p["down"]["nb"] for p in self.layers]
        self.max_bytes, self.mean_bytes = max(self.sizes), sum(self.sizes) / len(self.sizes)

    def lay(self):
        return dict(num_layers=self.L, num_experts=self.E, blob_bytes=self.max_bytes, inter=self.inter,
                    hidden=self.hidden, format="gguf")

    def submit(self, file, addr, key, urgent=False, prio=None):
        """3 parallel reads of expert key = (layer, expert) into addr: gate | up | down."""
        p, o, parts = self.layers[key[0]], 0, []
        for x in ("gate", "up", "down"):
            q = p[x]
            parts.append((addr + o, q["nb"], q["off"] + key[1] * q["nb"]))
            o += q["nb"]

        def read(j, now=False):  # now: a queued guess that became a demand read (MultiFuture.promote)
            kw = {} if prio is None else dict(prio=0 if now else prio)  # no prio: the file's own order (wrappers)
            return file.submit(*parts[j], urgent=urgent or now, layer=key[0], **kw)
        return MultiFuture([read(j) for j in range(3)], read)

    def nbytes(self, key):
        return self.sizes[key[0]]


FUSE_GU = os.environ.get("PT_FUSE_GU", "0") == "1"  # C10: off until measured (ABAB)


class GGUFExpert:
    """One expert's raw blocks in unified memory (views of the read buffer): x -> down(silu(gate x) * up x)."""
    __slots__ = ("g", "u", "d", "p", "gu", "mv")

    def __init__(self, buf, p, packed_prefill=False):
        from pockettitan.fast_mlx import ZSlot
        self.mv = (gk.extended_matvec if packed_prefill == 2 else
                   gk.expert_matvec if packed_prefill else gk.matvec)
        a, o = (buf.a, buf.off) if isinstance(buf, ZSlot) else (mx.array(buf), 0)
        ng, nu, nd = p["gate"]["nb"], p["up"]["nb"], p["down"]["nb"]
        self.g, self.u, self.d, self.p = a[o:o + ng], a[o + ng:o + ng + nu], a[o + ng + nu:o + ng + nu + nd], p
        # C10: gate and up of the same type and shape lie back to back: one matvec of 2 x out rows computes both (the
        # same per-row kernel: bit-identical), 2 kernels per expert instead of 3
        same = p["gate"]["kind"] == p["up"]["kind"] and p["gate"]["out"] == p["up"]["out"] and ng == nu
        self.gu = a[o:o + ng + nu] if same and FUSE_GU else None

    def __call__(self, x, gs=None, I=None, *, extended=False):
        p = self.p
        mv = gk.extended_matvec if extended else self.mv
        if self.gu is not None:
            n = p["gate"]["out"]
            hu = mv(p["gate"]["kind"], self.gu, x, 2 * n)
            h, u = hu[..., :n], hu[..., n:]
        else:
            h = mv(p["gate"]["kind"], self.g, x, p["gate"]["out"])
            u = mv(p["up"]["kind"], self.u, x, p["up"]["out"])
        return mv(p["down"]["kind"], self.d, nn.silu(h) * u, p["down"]["out"]).astype(x.dtype)
