"""FastQwen4 (pockettitan/fast_qwen4.py, the tiered decode engine) vs the reference pockettitan/torch_qwen4.py.

python tests/test_fast_qwen4.py                    CPU: the engine's own code on a tiny model, with the GPU-only parts
                                                   (Triton kernels, CUDA graphs, pinned memory) replaced by CPU
                                                   stand-ins, in fp32 and in bf16. Does not touch the GPU, does not test those parts.
python tests/test_fast_qwen4.py --gpu              same tiny model on the real GPU (kernels + graphs), ~1 GB VRAM
python tests/test_fast_qwen4.py --real <model_dir> real checkpoint (packed) on the GPU, teacher-forced WikiText-2: short runs, and
                                                   one past the position where the indexer starts to act

In the CPU stand-in of a graph capture, the first call of every graph runs its function once for nothing, as the real
warm-up does: state that is not undone shows up as an error.
"""
import argparse
import contextlib
import ctypes
import io
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

p = argparse.ArgumentParser()
p.add_argument("--gpu", action="store_true")
p.add_argument("--real", metavar="MODEL_DIR")
p.add_argument("--tokens", type=int, default=512)
p.add_argument("--long", type=int, default=2560)
a = p.parse_args()
if not (a.gpu or a.real):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pockettitan import cpu_ext, fast, fast_next, fast_qwen4, fused, pack_qwen4, planes  # noqa: E402
from pockettitan import torch_next as tn, torch_qwen4 as tq  # noqa: E402
from pockettitan.torch_model import dequant  # noqa: E402

ON_CPU = not (a.gpu or a.real)
assert not (ON_CPU and torch.cuda.is_available())


# ------------------------------------------------------------------------------------ CPU stand-ins for GPU-only parts
def _matrix(addr, out_f, in_f, bits, drop=0, gs=64):
    nw, ns = out_f * in_f * bits // 8, out_f * (in_f // gs) * 2
    raw = torch.frombuffer((ctypes.c_uint8 * (nw + 2 * ns)).from_address(addr), dtype=torch.uint8).clone()
    return dequant(raw[:nw].view(torch.int32).view(out_f, -1), raw[nw:nw + ns].view(torch.bfloat16).view(out_f, -1),
                   raw[nw + ns:].view(torch.bfloat16).view(out_f, -1), bits, gs, drop)


def qmv2_cpu(x, addr, out_f, in_f, bits=4, drop=None, aoff=0, gs=64, **_):
    y = torch.zeros(addr.numel(), out_f)
    for e, ad in enumerate(addr.tolist()):
        if ad:
            W = _matrix(ad + aoff, out_f, in_f, bits, 0 if drop is None else int(drop[e]), gs)
            y[e] = W @ (x if x.dim() == 1 else x[min(e, x.shape[0] - 1)]).float()
    return y.to(tn.BF)


class DeltaStepCPU:
    def __getitem__(self, grid):
        def run(ST, Q, K, V, G, BETA, OUT, DK, DV, BV):
            st = ST * G[:, None, None]
            d = (V - torch.einsum("hkv,hk->hv", st, K)) * BETA[:, None]
            st = st + K[:, :, None] * d[:, None, :]
            ST.copy_(st)
            OUT.copy_(torch.einsum("hkv,hk->hv", st, Q))
        return run


def moe_cpu_py(h, addr, w, n, D, I, GU, y, scratch, threads, G=64):
    """Stand-in of csrc/moe_cpu.c for fp32 activations (the C kernel takes bf16)."""
    def vec(ptr, k):
        return torch.frombuffer((ctypes.c_float * k).from_address(ptr), dtype=torch.float32)
    x, out = vec(h, D).clone(), torch.zeros(D)
    for j in range(n):
        gu = _matrix(addr[j], 2 * I, D, 4, gs=G) @ x
        out += w[j] * (_matrix(addr[j] + GU, D, I, 4, gs=G) @ (torch.nn.functional.silu(gu[:I]) * gu[I:]))
    vec(y, D).copy_(out)
    return 0


class Dummy:
    cuda_stream = 0

    def __getattr__(self, name):
        return lambda *x, **k: None


def graph_cpu(self, key, fn):
    """FastMoE._graph without CUDA: a throw-away warm-up run, the residual restored, then replays."""
    if not self.use_graphs:
        return fn
    if key not in self.graphs:
        save = self.x_d.clone()
        fn()
        self.x_d.copy_(save)
        self.graphs[key] = fn
    return fn


def launch_cpu(stream, fn, arg):
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(fn)(arg)
    return 0


@contextlib.contextmanager
def stand_ins(dtype):
    empty = torch.empty
    mods = [(m, "BF", dtype) for m in (tn, fused, fast, fast_next, fast_qwen4)]
    if ON_CPU:
        mods += [(fast, "qmv2", qmv2_cpu), (fast_qwen4, "qmv2", qmv2_cpu), (fast_qwen4, "_delta_step", DeltaStepCPU()),
                 (fast.FastMoE, "_graph", graph_cpu), (cpu_ext, "cuda_launch_host_func", lambda: launch_cpu),
                 (torch.cuda, "Event", Dummy), (torch.cuda, "current_stream", Dummy),
                 (torch.cuda, "synchronize", lambda *x: None), (torch.Tensor, "pin_memory", lambda t: t),
                 (torch, "empty", lambda *x, pin_memory=False, **k: empty(*x, **k))]
    old = [(o, n, getattr(o, n)) for o, n, _ in mods]
    for o, n, v in mods:
        setattr(o, n, v)
    try:
        yield
    finally:
        for o, n, v in old:
            setattr(o, n, v)


# --------------------------------------------------------------------------------------------------------- tiny model
def engine(d, dtype, **kw):
    kw = dict(dict(max_ctx=32, vram_gb=1.0, ram_gb=0.0, log=None, device="cpu" if ON_CPU else "cuda"), **kw)
    eng = fast_qwen4.FastQwen4(d, **kw)
    if dtype == torch.float32 and eng.cpu:
        eng.moe_cpu = moe_cpu_py
    return eng


def decode(eng, ids, start=0):
    """Teacher-forced logits after ids[start:]."""
    out = []
    for n, t in enumerate(ids):
        h = eng.step(t)
        if n >= start:
            out.append(eng.logits(h).float().cpu())
        eng.update_cache()
    return torch.stack(out)


@contextlib.contextmanager
def patched(obj, attr, fn):
    """obj.attr = fn(the old value) inside the block."""
    old = getattr(obj, attr)
    setattr(obj, attr, fn(old))
    try:
        yield
    finally:
        setattr(obj, attr, old)


def qsa_off(old):
    return fast_next.FastNext._full_attn


def stable_blocks(old):
    """qsa_blocks with ties broken by position. Scores are sums of relu: many are exactly 0, and just past the budget
    the cut falls among them, where topk's choice depends on the number of blocks passed (engine: whole bucket,
    reference: so far; its own static and stepwise runs differ too). Only for the tests that go there."""
    def f(scores, n_complete, k):
        s = scores.masked_fill(torch.arange(scores.shape[-1], device=scores.device) >= n_complete, float("-inf"))
        v, idx = (x[..., :k] for x in s.sort(dim=-1, descending=True, stable=True))
        return torch.zeros_like(s, dtype=torch.bool).scatter(-1, idx, v > float("-inf"))
    return f


def record(eng):
    """Log what every real (not forked) layer does: (layer, dropped, at 3 bits, read on demand), sets of expert ids."""
    log, forked, read, cpu_layer, fork, fetch = [], [], set(), eng._cpu_layer, eng._fork, eng._fetch_to_B

    def layer(now):
        if not forked:
            low = {kk[1] for kk in now if kk in eng.low}
            log.append((now[0][0], {kk[1] for kk, w in zip(now, eng.sc_h.tolist()) if w == 0}, low, set(read)))
            read.clear()
        cpu_layer(now)

    def do_fork(*x):
        forked.append(1)
        fork(*x)
        forked.clear()

    def do_fetch(keys, protect, wait, urgent=None, **kw):
        if wait or urgent:
            read.update(kk[1] for kk in keys if kk not in eng.loc and kk not in eng.inflight)
        fetch(keys, protect, wait, urgent, **kw)
    eng._cpu_layer, eng._fork, eng._fetch_to_B = layer, do_fork, do_fetch
    return log


def replay(te, M, log, tau, theta):
    """Reference logits with the drops and 3-bit uses of `log`; number of uses that break the skip / 3-bit rules."""
    from analysis.miss_policy import expert_W
    m, it, bad, cur = tq.Qwen4MoE(M.d), iter(log), 0, None
    route0 = m.route

    def route(i, x):
        nonlocal bad, cur
        cur = next(it)
        inds, sc = route0(i, x)
        es, ws = inds[0].tolist(), sc[0].tolist()
        kept = [e for e in es if e not in cur[1]]
        bad += cur[0] != i or not kept
        for e, w in zip(es, ws):
            bad += e in cur[1] and w > tau + 1e-4                                       # dropped, but heavy
            bad += e in cur[2] and w > theta + 1e-4                                     # 3 bits, but heavy
            bad += e in cur[3] and w < tau - 1e-4 and not (kept == [e] and w == max(ws))  # light, but read
        sc = sc * torch.tensor([[float(e in kept) for e in es]])
        return inds, sc / sc.sum(-1, keepdim=True)
    m.route, m.expert = route, lambda i, e: expert_W(m, i, e, int(e in cur[2]), None)
    R = te.steps(m, torch.tensor([M.ids]))[0]
    m.close()
    return R, bad


def tiny(dtype):
    """fp32 (CPU only): every run equals the reference. bf16 (GPU, or the stand-ins): rounding differences are
    amplified by a random model (rel 0.03), so a run must equal the graph-free run with the same settings, and that
    one must be clearly closer to the reference than a run without QSA, the smallest error to detect (rel 0.07)."""
    import test_qwen4_equivalence as te
    torch.manual_seed(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    exact, GB, res, F4 = dtype == torch.float32, 1e-9, [], fast_qwen4.FastQwen4
    TOL = 1e-4 if exact else 1e-3
    print(f"---- {dtype}, {'CPU stand-ins' if ON_CPU else 'GPU'}")

    def check(name, good, detail=""):
        res.append(bool(good))
        print(f"{name:72s} {detail}  {'PASS' if good else 'FAIL'}", flush=True)

    def same(name, X, R, expect=True):
        rel, top = te.err(X, R), (X.argmax(-1) == R.argmax(-1)).float().mean().item()
        check(name, (rel < TOL and top == 1) if expect else rel > 5 * TOL, f"rel {rel:.1e} top-1 {top:.3f}")

    def model(d, n, **over):
        M = SimpleNamespace(d=d, ids=te.sample_ids(1, n)[0].tolist(), eager={})
        torch.manual_seed(1)
        te.build(d, **over)
        pack_qwen4.main(d)
        m = tq.Qwen4MoE(d)
        M.ref = te.steps(m, torch.tensor([M.ids]))[0]
        m.close()
        return M

    def run(M, kw):
        eng = engine(M.d, dtype, **kw)
        X = decode(eng, M.ids[:kw["max_ctx"]])
        eng.close()
        return X

    def want(M, kw):
        """What a run with these settings must give."""
        n, cpu = kw["max_ctx"], kw.get("cpu_experts", False)
        if exact:
            return M.ref[:n]
        if (n, cpu) not in M.eager:
            kw = dict(kw, use_graphs=False, runahead=0, look=1)
            X = M.eager[n, cpu] = run(M, kw)
            rel = te.err(X, M.ref[:n])
            with patched(F4, "_full_attn", qsa_off):
                off = te.err(run(M, dict(kw, max_ctx=96)), M.ref) if not hasattr(M, "off") else M.off
            M.off = off
            check(f"no graphs vs reference, max_ctx = {n}, {'CPU' if cpu else 'GPU'} experts",
                  rel < (0.7 if n > 35 else 1.5) * off,  # n = 35: no QSA to detect
                  f"rel {rel:.1e} (QSA off: {off:.1e})")
        return M.eager[n, cpu]

    def control(name, M, kw, obj, attr, fn):
        R = want(M, kw)
        with patched(obj, attr, fn):
            same(f"control: {name} is detected", run(M, kw), R, expect=False)

    with tempfile.TemporaryDirectory() as tmp, stand_ins(dtype):
        M = model(Path(tmp) / "m", 90)  # budget 32: QSA inactive with max_ctx <= 35, active above
        d, ids = M.d, M.ids
        EB = fast.json.load(open(d / "experts_pc.json"))["blob_bytes"]
        # small: 12 A slots, 8 B slots for 40 experts, so many experts come from the file
        small = dict(max_ctx=96, vram_gb=12 * EB * GB, ram_gb=8 * EB * GB)
        cpu = dict(small, cpu_experts=True, cpu_threads=2)
        if not exact:  # which experts the CPU computes must not depend on read timing: rounding differs there
            cpu["swaps_per_token"] = 0
        for name, kw in [("all experts in VRAM, QSA active", dict(max_ctx=96)),
                         ("all experts in VRAM, no graphs", dict(max_ctx=96, use_graphs=False)),
                         ("disk misses, GPU experts (prefetch)", small),
                         ("disk misses, look = 2", dict(small, look=2)),
                         ("disk misses, CPU experts", cpu),
                         ("disk misses, CPU experts, runahead = 2", dict(cpu, runahead=2)),
                         ("CPU experts, one graph per token", dict(cpu, ram_gb=1.0))]:
            if exact and "per token" in name:
                continue  # its host callback is the C kernel, bf16 only
            R = want(M, kw)
            eng = engine(d, dtype, **kw)
            same(f"engine: {name}", decode(eng, ids), R)
            st = eng.stats
            if "disk" in name:
                check("    (there were disk reads)", st["missC"] + st["prefetch"] > 50)
            if "runahead" in name:
                check("    (there were forks over the PLE layer)", st["ra_forks"] > 20, f"{st['ra_forks']} forks")
            if "per token" in name:
                check("    (one graph)", set(k[0] for k in eng.graphs) == {"tok"})
            eng.reset()
            same("    again after reset()", decode(eng, ids), R)
            eng.reset()
            h = eng.prefill(ids)
            same("    prefill()", eng.logits(h).float().cpu()[None], R[-1:])
            eng.close()
        # QSA not loaded: same result up to the limit, "context full" after it
        R = want(M, dict(max_ctx=35))
        eng = engine(d, dtype, max_ctx=35)
        same("engine: max_ctx = 35 (indexer not loaded)", decode(eng, ids[:35]), R)
        check("    (indexer not loaded)", not eng.qsa and not any("idx" in P for P in eng.layers))
        try:
            eng.step(1)
            check("    position 35 refused", False)
        except AssertionError as e:
            check("    position 35 refused", "context full" in str(e))
        eng.close()
        # negative controls: each missing piece must be detected
        full, ahead = dict(max_ctx=96), dict(cpu, runahead=2)
        without = lambda buf: lambda old: lambda s, l: [x for x in old(s, l) if x[0] is not getattr(s, buf)]
        # (runahead would undo a capture's shift)
        control("PLE conv not undone at capture", M, cpu, F4, "_graph", lambda old: fast_next.FastNext._graph)
        control("stream weights not restored after a fork", M, ahead, F4, "_snap_states", without("inj_d"))
        control("PLE conv not restored after a fork", M, ahead, F4, "_snap_states", without("ple_s"))
        control("QSA off", M, full, F4, "_full_attn", qsa_off)
        control("no PLE", M, full, F4, "_ple", lambda old: lambda s, P, H: 0 * old(s, P, H))
        control("wrong n-gram rows", M, full, tq.NGram, "ids", lambda old: lambda s, h: 0 * old(s, h))
        R = want(M, full)
        eng = engine(d, dtype, **full)
        decode(eng, ids[:30])
        fast_next.FastNext.reset(eng)
        same("control: reset() without the PLE state is detected", decode(eng, ids), R, expect=False)
        eng.close()
        try:
            engine(d, dtype, defer_cap=2, cpu_experts=True)
            check("defer_cap refused", False)
        except NotImplementedError:
            check("defer_cap refused", True)

        # QSA starts mid-sequence (budget 256): the buckets S = 256, 512; below S = 260 _index only stores keys
        with patched(tq, "qsa_blocks", stable_blocks):
            M2 = model(Path(tmp) / "m2", 300, indexer_budget=256)
            M2.off = 0.1  # (in bf16, QSA off does not show among 300 positions: only a bound on the rounding noise)
            wide = dict(max_ctx=512)
            for name, kw in [("", wide), (", max_ctx = 301", dict(max_ctx=301)),
                             (", CPU experts, runahead = 2", dict(ahead, max_ctx=512))]:
                same(f"engine: QSA from position 259{name}", run(M2, kw), want(M2, kw))
            control("QSA off from position 259", M2, wide, F4, "_full_attn", qsa_off)
            control("index keys not stored while S = 256", M2, wide, F4, "_index",
                    lambda old: lambda s, P, h, S: None if S == 256 else old(s, P, h, S))

        # approximate modes: the engine's drops and 3-bit uses must follow the rules and give the reference's result
        def approx(name, stat, tau=0.0, theta=9.0, **kw):
            kw = dict(cpu, **kw)
            kw.update({k: v for k, v in (("skip_tau", tau), ("plane_theta", theta)) if v not in (0.0, 9.0)})
            eng = engine(d, dtype, **kw)
            log = record(eng)
            X, st = decode(eng, ids), eng.stats
            eng.close()
            R, bad = replay(te, M, log, tau, theta)
            check(f"{name}: " + ", ".join(stat), all(st[k] > n for k, n in stat.items()), str([st[k] for k in stat]))
            check("    (logged all of them)", sum(len(x[1]) for x in log) == st["skipped"] and len(log) == len(ids) * eng.L)
            rel = te.err(X, R)
            if exact:
                same("    vs the reference with the same drops / 3-bit uses", X, R)
                check("    skip and 3-bit rules", bad == 0, f"{bad} uses break them")
            else:
                check("    vs the reference with the same drops / 3-bit uses", rel < 0.5 * te.err(X, M.ref),
                      f"rel {rel:.1e} (exact reference: {te.err(X, M.ref):.1e})")
            same("    (they change the result)", X, M.ref, expect=False)
            return X, R
        approx("skip_tau = 0.45", dict(skipped=50), tau=0.45)
        approx("skip_tau = 0.45, runahead = 2", dict(skipped=50, ra_forks=20), tau=0.45, runahead=2)
        approx("skip_tau = 1.1 (all misses, but not all of a layer)", dict(skipped=50), tau=1.1)
        for ra in (0, 2):  # substitutes: the reference, forced to the experts and weights the engine used
            eng = engine(d, dtype, **dict(cpu, skip_tau=0.9, sub_ranks=4, runahead=ra))
            log, forked, cl, fork, good = [], [], eng._cpu_layer, eng._fork, []

            def layer(now):
                if not forked:
                    log.append((now[0][0], [e for _, e in now], eng.sc_h.tolist()))
                    good.extend(kk in eng.loc for kk, w in zip(now, eng.sc_h.tolist()) if w > 0)
                cl(now)

            def do_fork(*x):
                forked.append(1)
                fork(*x)
                forked.clear()
            eng._cpu_layer, eng._fork = layer, do_fork
            X, n = decode(eng, ids), eng.stats["substituted"]
            eng.close()
            m, it, nsub = tq.Qwen4MoE(d), iter(log), 0
            route0 = m.route

            def route(i, x):
                nonlocal nsub
                l, es, ws = next(it)
                true = route0(i, x)[0][0].tolist()
                nsub += sum(e not in true for e in es)
                good.append(l == i and len(set(es)) == len(es))
                return torch.tensor([es]), torch.tensor([ws])
            m.route = route
            R = te.steps(m, torch.tensor([ids]))[0]
            m.close()
            check(f"sub_ranks = 4, runahead = {ra}: substitutes resident and distinct", n > 20 and all(good), f"{n}")
            if exact:
                same("    vs the reference with the same experts", X, R)
                check("    count of substitutes", nsub == n, f"{nsub} {n}")
            else:
                check("    vs the reference with the same experts", te.err(X, R) < 0.5 * te.err(X, M.ref), f"{te.err(X, R):.1e} {te.err(X, M.ref):.1e}")
        eng = engine(d, dtype, **cpu)  # light prompt reading: the same as decoding it with the skip rule, the last token exact
        hs = []
        for pt in (0.45, None):
            eng.prefill_tau = pt
            eng.reset_all()
            s0 = eng.stats["skipped"]
            hs.append((eng.prefill(ids).clone(), eng.stats["skipped"] - s0))
        eng.reset_all()
        for n, t in enumerate(ids):
            eng.skip_tau = 0.45 if n + 1 < len(ids) else None
            h = eng.step(t)
            if n + 1 < len(ids):
                eng.update_cache()
        check("prefill_tau = 0.45", torch.equal(h, hs[0][0]) and hs[0][1] > 50, f"skipped {hs[0][1]}")
        check("prefill_tau = None: exact", hs[1][1] == 0 and not torch.equal(hs[0][0], hs[1][0]))
        eng.close()
        planes.convert(d, log=lambda *x, **k: None)
        same("engine: pc-blob-v2 file, 4 bits", run(M, cpu), want(M, cpu))
        approx("plane_theta = 0.6", dict(low_uses=20, upgrades=5), theta=0.6)
        approx("plane_theta = 0.6, skip_tau = 0.3, runahead = 2", dict(skipped=5, low_uses=20, upgrades=5), theta=0.6,
               tau=0.3, runahead=2)
        if exact:
            def forget(old):
                def end(s, ups):
                    s.low.difference_update(u[0] for u in ups)
                return end
            with patched(F4, "_upgrade_end", forget):
                eng = engine(d, dtype, plane_theta=0.6, **cpu)
                log = record(eng)
                X = decode(eng, ids)
                eng.close()
            same("control: missing 3 -> 4 bit upgrade is detected", X, replay(te, M, log, 0, 0.6)[0], expect=False)

        # check_checkpoint: each norm family stored as w instead of 1 + w
        with contextlib.redirect_stdout(io.StringIO()):
            good = tq.check_checkpoint(d)
            missed = []
            for x in te.FOLD:
                with patched(tq.SafetensorsReader, "get", lambda old: lambda s, n: old(s, n) - float(n.endswith(x))):
                    missed += [x] * tq.check_checkpoint(d)
        check("check_checkpoint: accepts the model, refuses any norm family stored as w", good and not missed, str(missed))
    return all(res)


# ---------------------------------------------------------------------------------------------------- real checkpoint
@torch.no_grad()
def reference(path, ids, start, qsa=False):
    """Reference run as a batch: row 0 is right, the others are broken on purpose: 1 = no PLE, 2 = wrong hash seed
    (qsa: 1 = QSA off). Returns the NLL per token [B, T - 1] and the logits after ids[start:] (qsa: rows 0 and 1)."""
    from analysis.miss_policy import expert_W, next_layer_experts
    from pockettitan.st_reader import SafetensorsReader
    m = tq.Qwen4MoE(path, device="cuda")
    rd, cur, B, T = SafetensorsReader(path), {}, 2 if qsa else 3, len(ids)
    ple, mask = m.ple, m.qsa_mask

    def expert(i, e):  # whole layer to the GPU once
        if cur.get("i") != i:
            cur.clear()
            cur.update(i=i, X=next_layer_experts(m, rd, i))
        return expert_W(m, i, e, 0, cur["X"])

    def broken_ple(i, H, ids, S):
        v = ple(i, H[:1], ids[:1], S)
        with patched(m.ngram, "mult", lambda old: wrong.mult):
            return torch.cat([v, torch.zeros_like(v), ple(i, H[2:], ids[2:], S)])

    def broken_mask(P, x, pos, S):
        k = mask(P, x, pos, S)
        if k is not None:
            k[1] = torch.ones_like(k[1]).tril()
        return k
    m.expert = expert
    if qsa:
        m.qsa_mask = broken_mask
    else:
        wrong = tq.NGram(path, dict(m.cfg, seed=m.cfg.get("seed", 1234) + 1))
        wrong.close()
        m.ple = broken_ple
    h, y, nll, R = m.hidden(torch.tensor([ids] * B)), torch.tensor(ids[1:] + ids[:1], device="cuda"), [], []
    cur.clear()
    for t in range(0, T, 64):
        z = m.logits(h[:, t:t + 64])
        nll.append(torch.nn.functional.cross_entropy(z.mT, y[t:t + 64].expand(B, -1), reduction="none").cpu())
        R.append(z[:B if qsa else 1, max(0, start - t):].cpu())
    m.close()
    return torch.cat(nll, 1)[:, :-1], torch.cat(R, 1)


@torch.no_grad()
def real(path):
    import gc
    import json
    from transformers import AutoTokenizer
    from bench.torch_quality import wikitext_ids
    torch.backends.cuda.matmul.allow_tf32 = False
    if not tq.check_checkpoint(path):
        return False
    eos = tq.flatten_config(json.load(open(Path(path) / "config.json")))["ngram_eos"]
    text = wikitext_ids(AutoTokenizer.from_pretrained(path))[1000:]
    ok, edge = True, 2051  # first position where the indexer acts

    def check(name, good):
        nonlocal ok
        ok &= bool(good)
        print(f"{name}  {'PASS' if good else 'FAIL'}", flush=True)

    def free():
        gc.collect()
        torch.cuda.empty_cache()

    n1, n2 = max(512, a.tokens), max(edge + 64, a.long)
    for n, start, runs in [(n1, 0, [("GPU tiers A=1.5GB B=3GB", {}), ("CPU experts A=1.5GB B=3GB", dict(cpu_experts=True))]),
                           (n2, edge, [("past position 2051, GPU tiers A=1.5GB B=3GB", {})])]:
        ids = text[:n]
        cut = n // 3
        ids[cut] = eos
        seen = torch.arange(n - 1) != cut - 1  # predicting the inserted EOS is not counted
        nll, R = reference(path, ids, start, qsa=start > 0)
        free()
        L = nll[:, seen]
        check(f"reference, {n} tokens with an EOS: mean NLL {L[0].mean():.3f} nats/token (ln(vocab) = 12.4)", L[0].mean() < 4.5)
        for j, name in enumerate(["QSA off"] if start else ["no PLE", "wrong n-gram hash seed"], 1):
            # the paired difference must be clear: the engine shares this code with the reference, so only NLL can tell
            x = (nll[j] - nll[0])[start:] if start else L[j] - L[0]
            msg, z = f"    {name}: NLL {x.mean():+.4f}", x.mean() / (x.std() / len(x) ** 0.5)
            if start:
                print(f"{msg} after position {start} (z = {z:.1f}, not required)")
            else:
                check(f"{msg} (z = {z:.1f}, required > 3)", z > 3)
        for name, kw in runs:
            eng = fast_qwen4.FastQwen4(path, max_ctx=n, vram_gb=1.5, ram_gb=3.0, **kw)
            X, st = decode(eng, ids, start), dict(eng.stats)
            print(f"  resident {eng.resident_gb:.2f} GB")
            eng.close()
            del eng
            free()
            rel = [((X - r).norm(dim=-1) / r.norm(dim=-1)).mean().item() for r in R]
            top1 = (X.argmax(-1) == R[0].argmax(-1)).float().mean().item()
            e = torch.nn.functional.cross_entropy(X[:-1], torch.tensor(ids[start + 1:]), reduction="none")
            dn = (e - nll[0, start:]).mean().item()
            off = f" (to QSA off: {rel[1]:.4f})" if start else ""
            check(f"{name}: rel logit err {rel[0]:.4f}{off} top-1 {top1:.3f} NLL {e.mean():.3f} ({dn:+.4f} vs reference); "
                  f"file reads {st['missC'] + st['prefetch']}",
                  # 0.05 at first; bf16 rounding noise alone gives 0.122-0.130 (analysis/qwen4_noise.py), so logits cannot show more
                  rel[0] < 0.15 and top1 >= 0.9 and abs(dn) < 0.05 and (not start or rel[0] < rel[1]))
    return ok


if __name__ == "__main__":
    if a.real:
        with patched(tq, "qsa_blocks", stable_blocks):
            good = real(a.real)
    else:
        good = all([tiny(t) for t in ([torch.float32, torch.bfloat16] if ON_CPU else [torch.bfloat16])])
    print("ALL PASS" if good else "SOME FAILED")
    sys.exit(0 if good else 1)
