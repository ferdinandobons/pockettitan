"""Hardware auto-configuration for the PC engine (pockettitan/fast.py, pockettitan/fast_next.py, bench/fast_run.py).

Probes this machine (OS; RAM size + memcpy bandwidth; GPU kind: CUDA / ROCm / Apple unified / none, free VRAM; CPU
cores + AVX2/AVX-512/NEON; random-read bandwidth of the packed expert file at queue depth 1 and 8 -> HDD / SATA /
NVMe class). Then, QUALITY FIRST (--quality exact | balanced | fast: budgets of skipped router weight, see QUALITY; measured PPL cost in docs/ENGINEERING.md), it picks the largest skip
threshold the quality budget allows at the resulting cache fraction, and the tier sizes / runahead that maximise the
*predicted* decode speed while leaving a safety margin (default >= 1.5 GB free RAM, >= 0.5 GB free VRAM). It prints
each setting with its reason, the predicted tok/s and the assumptions.
Modes: cuda (fast.py: VRAM + RAM + disk tiers), unified (Apple: one pool, MLX backend on the shared core, same skip rule), cpu (no GPU: one RAM tier;
forecast only, no engine yet). Everything outside "cuda on Windows + NVIDIA" is UNTESTED.

    python -m pockettitan.autoconfig --model ../models/Qwen3-Next-80B-A3B-Instruct-4bit --print-cmd
    python -m pockettitan.autoconfig --model PATH --budget_gb 8                 # one pool: RAM + VRAM together
    python -m pockettitan.autoconfig --model PATH --ram_budget_gb 8 --vram_budget_gb 8
    python -m pockettitan.autoconfig --model PATH --no-disk-test                # cached disk value (~/.pockettitan/hw.json)
    python -m pockettitan.autoconfig --model PATH --quality exact             # no skip rule
    python -m pockettitan.autoconfig --selftest                                 # planner on fake probes, no I/O

Speed model (calibrated on Qwen3-Next-80B on ONE PC, see ASSUMPTIONS):

    ms/token = t0 + loads * EB / B  - runahead_saving         (measured here: 45.9 + 3.51 * loads; B at QD8)
    loads    = L * k * m(f) * kappa(skip_tau)                  m: measured LFU miss curve (analysis/scaling_model.py)
    quality  = skipped energy E(tau, f) ~ E_ref(tau) * 0.26 / f  (docs/ADVISOR_2026-12-04b.md), mapped to PPL
    f        = (vram_gb + ram_gb) / (all routed expert bytes)

Budgets are caps on what pockettitan itself may use (resident weights + overheads + expert tiers); the safety margins
are applied separately to what the OS reports as available right now. Use the model to rank configurations, not to
promise a number: it is off by -31 % .. +23 % on the measured runs and the load count varies ~2x with the prompt.
No dependency beyond the standard library; psutil / torch / nvidia-smi are used only if present.
"""
import argparse
import ctypes
import json
import math
import mmap
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYS = platform.system()
ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home() / ".pockettitan" / "hw.json"
GB = 1e9  # the engine's vram_gb / ram_gb are in units of 1e9 bytes

# ---- calibration constants (Qwen3-Next-80B-A3B 4-bit, RTX 4060 8 GB, SATA SSD, Windows 11; E33/E37/E38) ----
T0_MS = 45.9            # ms/token with zero SSD loads (fit of ms/token = 45.9 + 3.51 * loads)
LAW_MS_PER_LOAD = 3.51  # (documentation only) == 1.77 MB / 0.504 GB/s: the per-load cost is the blob size over the disk bandwidth
VRAM_OVERHEAD_GB = 1.3  # CUDA context, activations, graphs, staging (E38: 7.7 GB device used = 1.4 resident + 5 tier + 1.3)
RAM_OVERHEAD_GB = 1.55  # Python + torch + tokenizer + CPU-expert buffers (E38: RSS 7.15 GB with a 5.6 GB RAM tier)
# Windows trims the working set after loading and after warm-up (pockettitan/wsmem.py, FastMoE.auto_trim): measured peak
# RSS 6030 MiB with a 4958 MiB RAM tier (80B, 8 GiB total, 2026-12-09) -> 1.12 GB; 1.2 keeps a little room.
if platform.system() == "Windows" and os.environ.get("POCKETTITAN_TRIM", "1") != "0":
    RAM_OVERHEAD_GB = 1.2
# Apple Silicon: no torch, no CUDA. MacBook Air M2 8 GB, 30B, cache 1.5 GB (E68): MLX peak 2.41 GB = resident 0.87 +
# cache 1.5 (+ 0.04), process RSS 1.8-2.2 GB including part of that -> about 0.5 GB beyond resident + cache.
if platform.system() == "Darwin":
    RAM_OVERHEAD_GB = 0.5
# Per model type, measured on the PC (CUDA): device VRAM minus resident minus VRAM tier, and peak RSS minus RAM tier.
# Qwen4-35B, 8 GiB total, 2026-12-10: VRAM 1.79 GB used with resident 1.34 and no tier (+0.45); RSS 5.39 GB with a 4.6 GB
# RAM tier (+0.79). Rounded up for a margin.
CUDA_OVERHEADS = {"qwen4_moe": (0.6, 0.9)}


def overheads(mi, mode="cuda"):
    """(VRAM, RAM) overhead in GB for this model: measured per model type where available, else the 80B calibration."""
    if mode == "cuda" and mi.get("model_type") in CUDA_OVERHEADS:
        vo, ro = CUDA_OVERHEADS[mi["model_type"]]
        return vo, min(ro, RAM_OVERHEAD_GB)
    return VRAM_OVERHEAD_GB, RAM_OVERHEAD_GB


REF_COPY_GBPS = 12.3    # single-thread memcpy on the calibration PC (probe_mem_bw, 64 MB)
# skip rule: tau -> (kappa = fraction of disk misses still read, E_ref = skipped energy x1e3/token at f = 0.26).
# kappa from the trace simulation (ADVISOR_2026-12-04b: 0.84 / 0.69 / 0.55 / 0.40 / 0.27; E33 measured 0.6 at 0.07,
# used here, conservative); E_ref from the same table, scaled to f = 0.26 with E ~ 1/f.
SKIP = {0.05: (0.85, 1.8), 0.06: (0.69, 4.8), 0.07: (0.60, 8.6), 0.085: (0.41, 14.8), 0.10: (0.27, 24.3)}
# quality mode -> (max tau, max skipped energy). Energy 11 ~ +0.8 % PPL, 20 ~ +2.8 % (2-point E29 calibration).
# balanced never exceeds the measured default 0.07 (decode PPL within CI at f ~0.25).
QUALITY = {"balanced": (0.07, 11.0), "fast": (0.10, 20.0)}
MIN_RAM_TIER_GB = 0.5   # disk reads land in RAM-tier slots: the tier cannot be empty
PINNED_LIMIT_GB = 9.5   # Windows page-locked limit (only without --cpu, when the RAM tier is pinned)


# ----------------------------------------------------------------------------------------------- probes ----
def _run(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _vm_avail(out, total):
    """Bytes macOS can hand out without touching apps' memory: total - (anonymous - purgeable) - wired - compressor
    (file cache is reclaimable). Falls back to free + inactive + purgeable + speculative on an older vm_stat."""
    page = int(out.split("page size of")[1].split()[0]) if "page size of" in out else 16384

    def get(k):
        for line in out.splitlines():
            if line.startswith(k + ":"):
                return int(line.split(":")[1].strip().rstrip("."))
        return None
    anon, wired, comp, purg = get("Anonymous pages"), get("Pages wired down"), get("Pages occupied by compressor"), get("Pages purgeable") or 0
    if anon is None or wired is None:
        return sum(get(k) or 0 for k in ("Pages free", "Pages inactive", "Pages purgeable", "Pages speculative")) * page
    return max(0, total - (anon - purg + wired + (comp or 0)) * page)


def _darwin_ram(samples=3, gap=0.5):
    """E77 (Mac session): median of 3 vm_stat readings 0.5 s apart (one reading moves 0.2-0.3 GB under load)."""
    import time
    total = int(_run(["sysctl", "-n", "hw.memsize"]).strip() or 0)
    vals = []
    for n in range(samples):
        if n:
            time.sleep(gap)
        vals.append(_vm_avail(_run(["vm_stat"]), total))
    return dict(total_gb=total / GB, avail_gb=sorted(vals)[len(vals) // 2] / GB, source="sysctl+vm_stat median of 3")


def probe_ram():
    """Total and available RAM in GB (available = what the OS can hand out without swapping)."""
    if SYS == "Darwin":  # E77: psutil's free + inactive swings with page moves; vm_stat below is steadier
        return _darwin_ram()
    try:
        import psutil
        vm = psutil.virtual_memory()
        return dict(total_gb=vm.total / GB, avail_gb=vm.available / GB, source="psutil")
    except ImportError:
        pass
    if SYS == "Windows":
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return dict(total_gb=m.ullTotalPhys / GB, avail_gb=m.ullAvailPhys / GB, source="GlobalMemoryStatusEx")
    if SYS == "Linux":
        kv = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            kv[k] = int(v.split()[0]) * 1024
        return dict(total_gb=kv["MemTotal"] / GB, avail_gb=kv.get("MemAvailable", kv["MemFree"]) / GB,
                    source="/proc/meminfo")
    return dict(total_gb=0.0, avail_gb=0.0, source="unknown")


def probe_gpu():
    """kind = cuda (backend cuda | rocm) | mps | none. Free VRAM from nvidia-smi (no CUDA context in this process) or, failing that,
    torch.cuda.mem_get_info (creates a context, allocates nothing else). Apple: unified memory, no VRAM pool."""
    if SYS == "Darwin" and platform.machine() == "arm64":
        return dict(kind="mps", name="Apple Silicon", free_gb=0.0, total_gb=0.0, count=1, source="platform",
                    note="unified memory: GPU and CPU share the RAM pool; the CUDA engine does not run here")
    if shutil.which("nvidia-smi"):
        out = _run(["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"])
        rows = [r.split(",") for r in out.strip().splitlines() if r.count(",") == 2]
        if rows:
            name, free, tot = rows[0]  # the engine uses cuda:0
            mib = 1048576 / GB
            return dict(kind="cuda", backend="cuda", name=name.strip(), free_gb=float(free) * mib, total_gb=float(tot) * mib,
                        count=len(rows), source="nvidia-smi")
    try:
        import torch
        if torch.cuda.is_available():
            free, tot = torch.cuda.mem_get_info(0)
            hip = getattr(torch.version, "hip", None)  # ROCm builds of torch expose AMD GPUs as "cuda"
            return dict(kind="cuda", backend="rocm" if hip else "cuda", name=torch.cuda.get_device_name(0), free_gb=free / GB, total_gb=tot / GB,
                        count=torch.cuda.device_count(), source="torch.cuda.mem_get_info")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return dict(kind="mps", name="Apple GPU (MPS)", free_gb=0.0, total_gb=0.0, count=1, source="torch.mps",
                        note="unified memory: GPU and CPU share the RAM pool; the CUDA engine does not run here")
    except ImportError:
        pass
    return dict(kind="none", name="", free_gb=0.0, total_gb=0.0, count=0, source="none")


def probe_cpu():
    arch = platform.machine().lower()
    logical = os.cpu_count() or 1
    physical = None
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    avx2 = avx512 = neon = False
    x86 = arch in ("x86_64", "amd64", "i386", "i686", "x86")
    if arch in ("arm64", "aarch64") or arch.startswith("armv8"):
        neon = True  # Advanced SIMD is mandatory on AArch64
    if SYS == "Windows" and x86:
        k32 = ctypes.windll.kernel32
        avx2 = bool(k32.IsProcessorFeaturePresent(40))    # PF_AVX2_INSTRUCTIONS_AVAILABLE
        avx512 = bool(k32.IsProcessorFeaturePresent(41))  # PF_AVX512F_INSTRUCTIONS_AVAILABLE
        if not avx2:  # older Windows builds do not know feature 40: ask torch (already a dependency)
            try:
                import torch
                cap = torch.backends.cpu.get_cpu_capability()
                avx2, avx512 = cap in ("AVX2", "AVX512"), cap == "AVX512"
            except Exception:
                pass
    elif SYS == "Linux":
        try:
            txt = open("/proc/cpuinfo").read()
            flags = set()
            for line in txt.splitlines():
                if line.startswith(("flags", "Features")):
                    flags |= set(line.split(":", 1)[1].split())
            avx2, avx512 = "avx2" in flags, "avx512f" in flags
            neon = neon or "asimd" in flags or "neon" in flags
            if physical is None:
                ids = {(b, c) for b, c in zip(
                    [l.split(":")[1].strip() for l in txt.splitlines() if l.startswith("physical id")],
                    [l.split(":")[1].strip() for l in txt.splitlines() if l.startswith("core id")])}
                physical = len(ids) or None
        except OSError:
            pass
    elif SYS == "Darwin":
        if x86:
            avx2 = _run(["sysctl", "-n", "hw.optional.avx2_0"]).strip() == "1"
            avx512 = _run(["sysctl", "-n", "hw.optional.avx512f"]).strip() == "1"
        if physical is None:
            physical = int(_run(["sysctl", "-n", "hw.physicalcpu"]).strip() or 0) or None
    return dict(arch=arch, logical=logical, physical=physical or logical, avx2=avx2, avx512=avx512, neon=neon)


def _open_direct(path):
    """(read(buf_addr, size, off), close(), direct?) with the OS cache bypassed where possible."""
    if SYS == "Windows":
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        k32.ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                                 ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]

        class OVL(ctypes.Structure):
            _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                        ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]
        h = k32.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x20000000 | 0x10000000, None)  # NO_BUFFERING|RANDOM
        if h in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_last_error(), "CreateFileW failed", str(path))

        def read(addr, size, off):
            o, n = OVL(Offset=off & 0xFFFFFFFF, OffsetHigh=off >> 32), wintypes.DWORD()
            if not k32.ReadFile(h, ctypes.c_void_p(addr), size, ctypes.byref(n), ctypes.byref(o)):
                raise OSError(ctypes.get_last_error(), "ReadFile failed")
            return n.value
        return read, lambda: k32.CloseHandle(h), True
    direct = SYS == "Linux" and hasattr(os, "O_DIRECT")
    try:
        fd = os.open(str(path), os.O_RDONLY | (os.O_DIRECT if direct else 0))
    except OSError:  # e.g. tmpfs / some network filesystems refuse O_DIRECT
        fd, direct = os.open(str(path), os.O_RDONLY), False
    if SYS == "Darwin":
        import fcntl
        fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
        direct = True

    def read(addr, size, off):
        buf = (ctypes.c_char * size).from_address(addr)
        return os.preadv(fd, [memoryview(buf).cast("B")], off)
    return read, lambda: os.close(fd), direct


def _read_blobs(path, blob_bytes, idx, nt):
    """Read the blobs idx with nt threads (queue depth nt), each with its own direct handle. -> (bytes, seconds, direct)"""
    nt = max(1, min(nt, len(idx)))
    bufs = [mmap.mmap(-1, blob_bytes) for _ in range(nt)]  # anonymous mmap: page-aligned (needed by direct I/O)
    addrs = [ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in bufs]
    handles = []  # B9: each handle closed even when a later open or a read fails

    def worker(t):
        rd, got = handles[t][0], 0
        for i in idx[t::nt]:
            got += rd(addrs[t], blob_bytes, i * blob_bytes)
        return got

    try:
        for _ in range(nt):
            handles.append(_open_direct(path))
        t0 = time.perf_counter()
        with ThreadPoolExecutor(nt) as ex:
            total = sum(ex.map(worker, range(nt)))
        dt = time.perf_counter() - t0
        direct = all(h[2] for h in handles)
    finally:
        for h in handles:
            try:
                h[1]()
            except OSError:
                pass
        del addrs
        for b in bufs:
            try:
                b.close()
            except BufferError:  # a ctypes view still alive: the GC frees it
                pass
    if total < len(idx) * blob_bytes:  # a short sample would overstate the bandwidth
        raise OSError(f"disk test: short read ({total} of {len(idx) * blob_bytes} bytes)")
    return total, dt, direct


def classify_disk(gbps_qd8, lat_qd1_ms, blob_mb):
    """Rough class from blob-sized random reads (not a spec sheet: SATA tops at ~0.55 GB/s, NVMe Gen3 ~3.5, Gen4 ~7)."""
    if gbps_qd8 < 0.25 and lat_qd1_ms > 6 * blob_mb:
        return "HDD (seek-bound)"
    if gbps_qd8 < 0.25:
        return "slow SSD / USB / network"
    if gbps_qd8 < 0.65:
        return "SATA SSD"
    if gbps_qd8 < 3.8:
        return "NVMe Gen3-class"
    if gbps_qd8 < 7.5:
        return "NVMe Gen4-class"
    return "NVMe Gen5-class"


def probe_disk(path, blob_bytes, sample_mb=64.0, qd=8, seed=None):
    """Random reads of whole blobs, direct I/O, at queue depth 1 (one thread) and `qd` (the engine uses 8 reader
    threads), sample_mb MB in total split between the two. The planner uses the QD-qd bandwidth; QD1 latency and the
    QD scaling say what kind of disk it is. Small samples are noisy (+-20 % at 16 MB)."""
    path = Path(path)
    if blob_bytes % 4096:
        raise ValueError("blob size not 4096-aligned: unbuffered reads impossible, disk test skipped")
    nblobs = path.stat().st_size // blob_bytes
    n = max(2, min(nblobs, int(sample_mb * 1e6 // blob_bytes)))
    idx = random.Random(seed).sample(range(nblobs), n)
    n1 = max(1, n // 3)  # QD1 is the slow one: a third of the sample
    b1, t1, d1 = _read_blobs(path, blob_bytes, idx[:n1], 1)
    b8, t8, d8 = _read_blobs(path, blob_bytes, idx[n1:], qd)
    g1, g8 = b1 / t1 / GB, b8 / t8 / GB
    lat1 = t1 / n1 * 1e3
    return dict(gbps=g8, gbps_qd1=g1, qd=qd, qd_scaling=g8 / g1, lat_qd1_ms=lat1,
                ms_per_load=blob_bytes / (g8 * GB) * 1e3, kind=classify_disk(g8, lat1, blob_bytes / 1e6),
                blobs=n, mb=(b1 + b8) / 1e6, direct=d1 and d8, file=str(path.resolve()), when=time.strftime("%Y-%m-%d %H:%M"))


def probe_mem_bw(mb=64):
    """Single-thread memcpy bandwidth (GB/s of bytes copied), best of 5 over an mb-MB buffer (2 x mb MB of RAM).
    A rough indicator only: multi-thread read bandwidth is typically 2-4x higher."""
    n = int(mb * 1e6)
    a, b = bytearray(n), bytearray(n)
    pa, pb = (ctypes.c_char * n).from_buffer(a), (ctypes.c_char * n).from_buffer(b)
    ctypes.memmove(pb, pa, n)  # touch the pages
    best = 0.0
    for _ in range(5):
        t = time.perf_counter()
        ctypes.memmove(pb, pa, n)
        best = max(best, n / (time.perf_counter() - t) / GB)
    del pa, pb
    return dict(copy_gbps=best, mb=mb)


def load_cache():
    try:
        return json.loads(CACHE.read_text())
    except (OSError, ValueError):
        return {}


def save_cache(c):
    try:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(c, indent=1))
    except OSError as e:
        print(f"  (could not write {CACHE}: {e})")


# ------------------------------------------------------------------------------------------- model info ----
def model_info(path):
    """Shape of the packed expert file (pockettitan/pack_pc.py) and an estimate of the resident (non-expert) part."""
    p = Path(path)
    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    from pockettitan.model_config import flatten_config
    cfg = flatten_config(cfg)
    k = cfg.get("num_experts_per_tok") or cfg.get("text_config", {}).get("num_experts_per_tok")
    lay_f = p / "experts_pc.json"
    if lay_f.exists():
        lay = json.loads(lay_f.read_text(encoding="utf-8"))
        L, E, EB = lay["num_layers"], lay["num_experts"], lay["blob_bytes"]
        packed = (p / "experts_pc.bin").exists()
    else:  # not packed yet: estimate from the config (4 bits + bf16 scale and bias per group)
        L, E = cfg["num_hidden_layers"], cfg["num_experts"]
        inter = cfg.get("moe_intermediate_size") or cfg["intermediate_size"]
        from pockettitan.model_config import expert_group_size
        EB = int(3 * cfg["hidden_size"] * inter * (4 + 32 / expert_group_size(cfg)) / 8)
        packed = False
    st = sum(f.stat().st_size for f in p.glob("*.safetensors"))
    emb, in_shards = 0, None
    if st:  # Qwen4's n-gram table is read from disk by row by every engine; the token embedding only by the CUDA one
        from pockettitan.core.packfile import header  # headers only, no torch: runs on the Mac too
        try:
            w = [(k, v["data_offsets"][1] - v["data_offsets"][0]) for f in sorted(p.glob("*.safetensors"))
                 for k, v in header(f)[1].items() if k != "__metadata__"]
            st -= sum(n for k, n in w if ".ngram_embedding." in k)
            emb = sum(n for k, n in w if k.startswith("model.embed_tokens."))
            in_shards = sum(n for k, n in w if ".switch_mlp." in k)  # 0 for slim checkpoints (bench/fetch_slim.py)
        except (ValueError, OSError, KeyError, TypeError):  # unreadable headers: keep the plain file sizes
            pass
    n_e = L * E * EB
    # resident = shards minus the expert tensors they really hold (a slim checkpoint holds none: they are only in
    # experts_pc.bin); N_e_gb is always the whole expert set
    held = in_shards if in_shards is not None else (0 if (p / "SLIM.md").exists() or (p / ".slim_state.json").exists() else n_e)
    resident = max(0.3, (st - held) / GB) if st else 1.4
    return dict(path=str(p), model_type=cfg.get("model_type", "?"), L=L, E=E, k=k, EB=EB, N_e_gb=n_e / GB,
                resident_gb=resident, embed_gb=emb / GB, packed=packed, bin=str(p / "experts_pc.bin"))


# ----------------------------------------------------------------------------------------- speed model ----
def _fallback_curve(f):
    """Power law through the 80B LFU points (0.10, 0.264) and (0.50, 0.0284), linear to 0 at f = 1."""
    if f >= 1:
        return 0.0
    if f >= 0.5:
        return 0.0284 * (1 - f) / 0.5
    return min(1.0, 0.264 * (f / 0.10) ** (math.log(0.0284 / 0.264) / math.log(5)))


def get_curve(E):
    """The measured miss curve (80B for >= 256 experts per layer, 30B otherwise; docs/SCALING.md)."""
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from analysis.scaling_model import miss_curve
        name = "80B" if E >= 256 else "30B"
        return miss_curve(name), f"analysis/scaling_model.py miss_curve('{name}') (LFU, WikiText-2 decode)"
    except Exception as e:  # noqa: BLE001  (missing results/fraction_sweep.json, etc.)
        return _fallback_curve, f"fallback power law (80B points; scaling_model not importable: {type(e).__name__})"


def skip_energy(tau, f):
    """Quality proxy: skipped energy x1e3 per token (docs/ADVISOR_2026-12-04b.md, trace simulation on the 80B).
    Fit E(tau, f) = E_ref(tau) * (0.26 / f); max error ~10 % on the 12 simulated points (f 0.095-0.26)."""
    return 0.0 if tau is None else SKIP[tau][1] * 0.26 / max(f, 1e-3)


def ppl_cost_pct(energy):
    """Energy -> static PPL increase, linear through the two E29 calibration points (8.4 -> +0.22 %, 24.3 -> +3.8 %)."""
    if energy <= 8.4:
        return 0.22 * energy / 8.4
    return 0.22 + (3.8 - 0.22) / (24.3 - 8.4) * (energy - 8.4)


def choose_tau(f, quality):
    """Quality first: the largest tau whose proxy cost stays inside the quality budget at this cache fraction."""
    if quality == "exact":
        return None, "exact: no skip rule (output identical to the full model)"
    cap, limit = QUALITY[quality]
    ok = [t for t in SKIP if t <= cap and skip_energy(t, f) <= limit]
    if not ok:
        return None, (f"{quality}: even tau {min(SKIP)} exceeds the budget at f = {f:.3f} "
                      f"(energy {skip_energy(min(SKIP), f):.1f} > {limit}): skip rule disabled")
    t = max(ok)
    e = skip_energy(t, f)
    measured = " (PPL measured at f ~0.25: within CI)" if t == 0.07 and f >= 0.22 else " (PPL NOT measured here: proxy only)"
    return t, (f"{quality}: tau {t} = largest with skipped energy {e:.1f} <= {limit} at f = {f:.3f}, "
               f"est. PPL +{ppl_cost_pct(e):.1f} %{measured}")


def runahead_saving_ms(R, disk_ms):
    """E37 (3 prompts, R = 4): the fork recovers ~25 % of the disk time and costs ~16 % of it; net ~0.10 * disk - 3 ms.
    R = 8 measured no better than R = 4, so only 0 and 4 are offered. Capped at 16 ms, the largest saving measured
    (disk times above ~175 ms/token were never measured with runahead)."""
    return min(16.0, max(0.0, 0.10 * disk_ms - 3.0)) if R else 0.0


def predict(mi, cache_gb, gbps, curve, skip_tau=None, runahead=0, t0_ms=T0_MS):
    f = min(1.0, cache_gb / mi["N_e_gb"])
    m = curve(f)
    loads = mi["L"] * mi["k"] * m * (SKIP[skip_tau][0] if skip_tau else 1.0)
    ms_load = mi["EB"] / (gbps * GB) * 1e3
    disk = loads * ms_load
    ms = t0_ms + disk - runahead_saving_ms(runahead, disk)
    return dict(f=f, miss=m, loads=loads, ms_per_load=ms_load, disk_ms=disk, ms=ms, tok_s=1000.0 / ms,
                tok_s_overlap=1000.0 / max(t0_ms, disk), t0_ms=t0_ms)


def estimate_t0(mode, mi, hw, t0_override=None):
    """Compute time per token with no disk loads. cuda: measured on this PC (45.9 ms). cpu-only / unified: a GUESS from
    the bytes touched per token (active experts + resident part) over ~3x single-thread copy bandwidth, x2 for compute
    inefficiency, + 10 ms of per-layer overhead. UNTESTED: no such engine has run yet."""
    if t0_override is not None:
        return t0_override, "given with --t0_ms"
    if mode == "cuda":
        note = "measured on this PC (RTX 4060 + 12-thread AVX2, 80B)"
        if hw["gpu"].get("backend") == "rocm":
            note += "; ROCm GPU: UNTESTED, same t0 assumed"
        return T0_MS, note
    bw = hw.get("mem", {}).get("copy_gbps") or REF_COPY_GBPS
    touched = mi["L"] * mi["k"] * mi["EB"] / GB + mi["resident_gb"]
    t0 = 2 * touched / (3 * bw) * 1e3 + 10.0
    return t0, f"GUESS (UNTESTED): {touched:.2f} GB touched/token at ~3 x {bw:.1f} GB/s copy bandwidth, x2, + 10 ms"


def plan(hw, mi, ram_budget=None, vram_budget=None, pool_budget=None, ram_margin=1.5, vram_margin=0.5,
         quality="exact", t0_ms=None, curve=None, curve_name=""):
    """Pick the engine, tier sizes and flags: quality budget first, then maximum predicted speed.
    hw: dict(ram=probe_ram(), gpu=probe_gpu(), cpu=probe_cpu(), disk=dict(gbps=...), mem=dict(copy_gbps=...))."""
    notes, warn, why = [], [], {}
    gpu, ram, cpu = hw["gpu"], hw["ram"], hw["cpu"]
    if curve is None:
        curve, curve_name = get_curve(mi["E"])
    mode = {"cuda": "cuda", "mps": "unified"}.get(gpu["kind"], "cpu")
    if mode == "cuda":  # the CUDA engine reads the token embedding from disk per token (fast.DiskRows): not resident
        mi = dict(mi, resident_gb=max(0.3, mi["resident_gb"] - mi.get("embed_gb", 0)))
    if not mi["packed"]:
        warn.append(f"experts not packed yet: run `pockettitan pack --model {mi['path']}` first (sizes estimated)")
    if not (cpu["avx2"] or cpu["neon"]):
        warn.append("no AVX2/NEON: the CPU expert kernel uses its scalar path; CPU-side compute much slower than assumed")
    elif cpu["neon"] and not cpu["avx2"]:
        warn.append("ARM CPU: moe_cpu.c has no NEON path yet (scalar code + auto-vectorisation): UNTESTED")
    VO, RO = overheads(mi, mode)
    r_cap = ram["avail_gb"] - ram_margin - RO
    if ram_budget is not None:
        r_cap = min(r_cap, ram_budget - RO)
    vram_gb = 0.0
    if mode == "cuda":
        engine = "fast"
        v_fixed = mi["resident_gb"] + VO
        v_cap = gpu["free_gb"] - vram_margin - v_fixed
        if vram_budget is not None:
            v_cap = min(v_cap, vram_budget - v_fixed)
        if v_cap < 0:
            return dict(ok=False, mode=mode, reason=(
                f"VRAM: {gpu['free_gb']:.2f} GB free, need >= {v_fixed + vram_margin:.2f} GB (resident "
                f"{mi['resident_gb']:.2f} + overhead {VO} + margin {vram_margin}); GPU busy?"))
        if pool_budget is not None:  # one pool: RAM tier first, the rest to VRAM
            # Every disk read lands in the RAM tier; a small one thrashes. 80B at 8 GB total, exact: VRAM 3.8 + RAM 0.5
            # gave 1.03 tok/s (scale_80b_8gb_exact), VRAM 0.6 + RAM 4.0 gave 1.69 (E67).
            room = pool_budget - v_fixed - RO
            if room < MIN_RAM_TIER_GB:
                return dict(ok=False, mode=mode, reason=f"budget {pool_budget} GB < fixed part "
                            f"{v_fixed + RO:.2f} GB + minimum RAM tier {MIN_RAM_TIER_GB} GB")
            r_cap = min(r_cap, room)
            v_cap = min(v_cap, room - max(r_cap, MIN_RAM_TIER_GB))
            why["split"] = "single pool: RAM tier filled first (every disk read lands there), the rest to VRAM"
        else:
            why["split"] = "each tier as large as free memory minus margins (and budgets) allows"
        vram_gb = math.floor(max(0.0, v_cap) * 10) / 10
        why["vram_gb"] = (f"free {gpu['free_gb']:.2f} - margin {vram_margin} - resident {mi['resident_gb']:.2f} "
                          f"- overhead {VO}" + (f", capped by budget" if vram_budget or pool_budget else ""))
        if gpu.get("backend") == "rocm":
            warn.append("AMD/ROCm GPU: Triton kernels should compile, CUDA graphs map to HIP graphs: UNTESTED")
    else:
        # no discrete VRAM: one RAM pool for resident weights + experts (unified memory on Apple; RAM on CPU-only)
        r_cap -= mi["resident_gb"]
        if pool_budget is not None:
            r_cap = min(r_cap, pool_budget - RO - mi["resident_gb"])
        engine = "mlx" if mode == "unified" else "none-yet"
        why["split"] = ("unified memory: one pool (resident + experts in RAM), the GPU reads it in place" if mode ==
                        "unified" else "no GPU: one RAM tier, every expert computed by the CPU")
        if mode == "unified":
            warn.append("Apple Silicon: MLX backend on the shared core (pockettitan/fast_mlx.py): same expert file, cache "
                        "policy, skip rule and substitutes as the PC; no runahead yet")
        else:
            warn.append("CPU-only: no engine in this repo runs without a GPU today (fast.py needs CUDA): the plan is a "
                        "forecast for the CPU backend proposed in docs/PLATFORMS.md")
    if r_cap < MIN_RAM_TIER_GB:
        return dict(ok=False, mode=mode, reason=(
            f"RAM: {ram['avail_gb']:.2f} GB available, need >= "
            f"{RO + MIN_RAM_TIER_GB + ram_margin + (mi['resident_gb'] if mode != 'cuda' else 0):.2f} GB "
            f"(overhead {RO} + min tier {MIN_RAM_TIER_GB} + margin {ram_margin}"
            + (f" + resident {mi['resident_gb']:.2f})" if mode != "cuda" else ")")))
    ram_gb = math.floor(r_cap * 10) / 10
    why["ram_gb"] = (f"available {ram['avail_gb']:.2f} - margin {ram_margin} - overhead {RO}"
                     + (f" - resident {mi['resident_gb']:.2f}" if mode != "cuda" else "")
                     + (", capped by budget" if ram_budget or pool_budget else ""))
    full = mi["N_e_gb"]
    if vram_gb >= full:
        vram_gb, ram_gb = math.ceil(full * 10) / 10, MIN_RAM_TIER_GB
        why["vram_gb"] += "; all experts fit in VRAM"
    elif vram_gb + ram_gb > full:
        ram_gb = max(MIN_RAM_TIER_GB, math.ceil((full - vram_gb) * 10) / 10)
        why["ram_gb"] += "; trimmed: all experts fit"
    cache = vram_gb + ram_gb
    f = min(1.0, cache / full)
    t0, t0_note = estimate_t0(mode, mi, hw, t0_ms)
    gbps = hw["disk"]["gbps"]
    # 1. quality: the skip threshold allowed by the budget at this cache fraction
    tau, why["skip_tau"] = choose_tau(f, quality)
    use_cpu = mode == "cuda"  # fast.py: CPU experts (needed by skip / runahead); unified/cpu: n/a or implicit
    if mode == "cuda":
        why["cpu"] = "RAM-tier experts computed by the CPU (pageable RAM, no pinned limit; needed by skip_tau/runahead)"
    # 2. speed: runahead only where the engine has it and the model says it pays
    best = None
    for R in ((0, 4) if mode == "cuda" else (0,)):
        p = predict(mi, cache, gbps, curve, tau, R, t0)
        if best is None or p["ms"] < best[1]["ms"] - 2.0:  # runahead only if it saves >= 2 ms (fork cost noise)
            best = (R, p)
    R, pr = best
    why["runahead"] = (f"R = 4 saves ~{runahead_saving_ms(4, pr['disk_ms']):.0f} ms/token (E37 fit 0.10 x disk ms - 3, cap 16)"
                       if R else ("no disk time to hide" if mode == "cuda" else "not implemented on this engine"))
    threads = cpu["physical"] if cpu["physical"] and cpu["physical"] < 12 else 12
    disk = hw["disk"]
    if disk.get("kind", "").startswith("HDD"):
        warn.append("HDD: every miss costs a seek; 8 concurrent readers may not scale (QD scaling "
                    f"{disk.get('qd_scaling', 0):.1f}x); maximise the cache, expect < 1 tok/s unless f is large")
    if disk.get("qd_scaling") and disk["qd_scaling"] < 1.3 and not disk.get("kind", "").startswith("HDD"):
        notes.append(f"disk barely scales with queue depth ({disk['qd_scaling']:.1f}x QD1 -> QD{disk.get('qd', 8)})")
    mem = hw.get("mem", {}).get("copy_gbps")
    if mem and mode == "cuda" and abs(mem / REF_COPY_GBPS - 1) > 0.3:
        notes.append(f"memory copy {mem:.1f} GB/s vs {REF_COPY_GBPS} on the calibration PC: CPU-expert time, "
                     "hence t0, will differ")
    if mi["model_type"] != "qwen3_next":
        warn.append(f"{mi['model_type']}: t0, overheads and the skip-energy quality proxy were calibrated on "
                    "Qwen3-Next-80B only: treat the speed AND the quality estimate as unverified for this model")
    if quality == "fast":
        notes.append("fast: the proxy-to-PPL map is a 2-point linear fit (E29); verify with bench/run_quality_decode.py")
    used_v = (mi["resident_gb"] + VO + vram_gb) if mode == "cuda" else 0.0
    used_r = RO + ram_gb + (mi["resident_gb"] if mode != "cuda" else 0.0)
    return dict(ok=True, mode=mode, engine=engine, vram_gb=vram_gb, ram_gb=ram_gb, cpu=use_cpu, skip_tau=tau,
                runahead=R, cpu_threads=threads, quality=quality, pred=pr, t0_note=t0_note, curve=curve_name,
                why=why, notes=notes, warnings=warn, vram_used_gb=used_v, ram_used_gb=used_r,
                free_ram_left_gb=ram["avail_gb"] - used_r,
                free_vram_left_gb=(gpu["free_gb"] - used_v) if mode == "cuda" else None,
                est_ppl_pct=ppl_cost_pct(skip_energy(tau, pr["f"])))


def fast_run_args(pl):
    a = ["--vram_gb", f"{pl['vram_gb']:g}", "--ram_gb", f"{pl['ram_gb']:g}"]
    if pl["cpu"]:
        a.append("--cpu")
        if pl["cpu_threads"] != 12:
            a += ["--cpu_threads", str(pl["cpu_threads"])]
    if pl["skip_tau"] is not None:
        a += ["--skip_tau", f"{pl['skip_tau']:g}"]
    if pl["runahead"]:
        a += ["--runahead", str(pl["runahead"])]
    return a


def command(pl, model):
    m = json.dumps(str(model))
    if pl["engine"] == "fast":
        return f"python bench/fast_run.py --model {m} " + " ".join(fast_run_args(pl)) + " --tokens 256"
    if pl["engine"] == "mlx":
        return (f"python bench/run_engine.py --model {m} --cache_gb {pl['ram_gb']:g} --policy lfu --tokens 256"
                "   # needs the MLX pack (pockettitan/pack.py); UNTESTED with this planner")
    return "(no command: CPU-only engine not implemented yet, see docs/PLATFORMS.md 'Backend abstraction plan')"


def report(hw, mi, pl):
    g, r, c, d, m = hw["gpu"], hw["ram"], hw["cpu"], hw["disk"], hw.get("mem", {})
    print(f"OS {SYS}; RAM {r['total_gb']:.1f} GB total, {r['avail_gb']:.1f} GB available ({r['source']})"
          + (f", memcpy {m['copy_gbps']:.1f} GB/s" if m.get("copy_gbps") else ""))
    print(f"GPU {g['kind']}{'/' + g['backend'] if g.get('backend') else ''} {g['name']} "
          f"{g['free_gb']:.2f}/{g['total_gb']:.2f} GB free ({g['source']})")
    print(f"CPU {c['arch']} {c['physical']} cores / {c['logical']} threads, avx2={c['avx2']} avx512={c['avx512']} "
          f"neon={c['neon']}")
    qd = (f", QD1 {d['gbps_qd1']:.3f} GB/s ({d['lat_qd1_ms']:.1f} ms/blob), scaling {d['qd_scaling']:.1f}x, "
          f"{d.get('kind', '?')}") if d.get("gbps_qd1") else ""
    print(f"disk: QD{d.get('qd', 8)} {d['gbps']:.3f} GB/s for {mi['EB'] / 1e6:.2f} MB random blob reads{qd} "
          f"[{d.get('source', '')}]")
    print(f"model: {mi['model_type']} L={mi['L']} E={mi['E']} k={mi['k']} blob {mi['EB'] / 1e6:.2f} MB, routed experts "
          f"{mi['N_e_gb']:.1f} GB, resident ~{mi['resident_gb']:.2f} GB (safetensors - experts)")
    if g.get("note"):
        print("note:", g["note"])
    if not pl["ok"]:
        print(f"NO PLAN ({pl.get('mode')}):", pl["reason"])
        return
    p = pl["pred"]
    print(f"\nplan [{pl['mode']}, engine {pl['engine']}, quality {pl['quality']}]:")
    rows = [("vram_gb", pl["vram_gb"], pl["why"].get("vram_gb", "no discrete VRAM")),
            ("ram_gb", pl["ram_gb"], pl["why"]["ram_gb"]), ("split", "", pl["why"]["split"]),
            ("cpu", pl["cpu"], pl["why"].get("cpu", "-")), ("skip_tau", pl["skip_tau"], pl["why"]["skip_tau"]),
            ("runahead", pl["runahead"], pl["why"]["runahead"])]
    for k, v, w in rows:
        print(f"  {k:9s} {str(v):6s} {w}")
    vl = pl["free_vram_left_gb"]
    print(f"  expected use: RAM {pl['ram_used_gb']:.2f} GB (free left {pl['free_ram_left_gb']:.2f})"
          + (f", VRAM {pl['vram_used_gb']:.2f} GB (free left {vl:.2f})" if vl is not None else ""))
    print(f"predicted: {p['tok_s']:.2f} tok/s ({p['ms']:.0f} ms/token = t0 {p['t0_ms']:.1f} + {p['loads']:.1f} loads x "
          f"{p['ms_per_load']:.2f} ms - runahead {runahead_saving_ms(pl['runahead'], p['disk_ms']):.0f}); "
          f"overlap bound {p['tok_s_overlap']:.2f}; est. quality cost PPL +{pl['est_ppl_pct']:.1f} %")
    print(f"  prompt spread (loads x0.7 .. x1.4, as E38's 25..46): "
          f"{1000 / (p['t0_ms'] + 0.7 * p['disk_ms']):.1f} .. {1000 / (p['t0_ms'] + 1.4 * p['disk_ms']):.1f} tok/s")
    print("assumptions:")
    for s in [f"miss curve: {pl['curve']}; miss rate {p['miss']:.3f} at f = {p['f']:.3f}",
              f"t0 = {p['t0_ms']:.1f} ms: {pl['t0_note']}",
              "per-load cost = blob size / measured QD8 bandwidth (this PC: 1.77 MB / 0.504 GB/s = 3.51 ms, the law)",
              f"overheads: VRAM {VRAM_OVERHEAD_GB} GB, RAM {RAM_OVERHEAD_GB} GB (E38 peaks); quality proxy: skipped "
              "energy (ADVISOR_2026-12-04b) mapped to PPL by the 2 E29 points",
              "model accuracy: -31 % .. +23 % on the measured runs; rank configurations with it, do not promise"] \
            + pl["notes"]:
        print("  -", s)
    for w in pl["warnings"]:
        print("⚠️  WARNING:", w)


# ------------------------------------------------------------------------------------------- self-test ----
def selftest():
    """Planner on fake probes (no disk, GPU or RAM probing). Checks feasibility logic, margins, quality modes, the
    platform modes and that the prediction for this PC's E38 setting lands near the measured 5.0-7.8 tok/s."""
    mi = dict(path="(fake 80B)", model_type="qwen3_next", L=48, E=512, k=10, EB=1769472, N_e_gb=48 * 512 * 1769472 / GB,
              resident_gb=1.36, packed=True, bin="")
    cpu = dict(arch="amd64", logical=24, physical=12, avx2=True, avx512=False, neon=False)
    gpu = dict(kind="cuda", backend="cuda", name="fake RTX 4060", free_gb=7.9, total_gb=8.59, count=1, source="fake")
    ram = dict(total_gb=32.0, avail_gb=8.0, source="fake")
    hw = dict(gpu=gpu, ram=ram, cpu=cpu, disk=dict(gbps=0.504, source="fake"), mem=dict(copy_gbps=12.3))
    fb = dict(curve=_fallback_curve, curve_name="fallback")
    fails = 0

    def check(name, cond, extra=""):
        nonlocal fails
        fails += not cond
        print(f"  [{'ok' if cond else 'FAIL'}] {name} {extra}")

    print("selftest: planner on fake probes")
    p = predict(mi, 10.6, 0.504, _fallback_curve)
    check("per-load cost = 3.51 ms at 0.504 GB/s", abs(p["ms_per_load"] - 3.51) < 0.02, f"({p['ms_per_load']:.3f})")
    check("energy proxy reproduces calibration (tau .07, f .26 -> 8.4)", abs(skip_energy(0.07, 0.26) - 8.4) < 0.5)
    check("PPL map: 24.3 -> 3.8 %", abs(ppl_cost_pct(24.3) - 3.8) < 1e-6)
    check("disk classes", classify_disk(0.15, 20, 1.77).startswith("HDD") and classify_disk(0.5, 4, 1.77) == "SATA SSD"
          and classify_disk(3.0, 0.3, 1.77).startswith("NVMe Gen3") and classify_disk(6.5, .2, 1.77).startswith("NVMe Gen4"))
    # this PC under the E38 setting (8 GB available, 8 GB VRAM card)
    global RAM_OVERHEAD_GB
    saved, RAM_OVERHEAD_GB = RAM_OVERHEAD_GB, 1.55  # E38 ran without the working-set trim
    pl = plan(hw, mi, **fb)
    RAM_OVERHEAD_GB = saved
    check("E38-like plan feasible", pl["ok"], str(pl.get("reason", "")))
    if pl["ok"]:
        check("RAM margin >= 1.5 GB", pl["free_ram_left_gb"] >= 1.5 - 1e-9, f"(left {pl['free_ram_left_gb']:.2f})")
        check("VRAM margin >= 0.5 GB", pl["free_vram_left_gb"] >= 0.5 - 1e-9, f"(left {pl['free_vram_left_gb']:.2f})")
        check("balanced at f~0.23: skip 0.07 + runahead 4 + cpu", pl["skip_tau"] == 0.07 and pl["runahead"] == 4
              and pl["cpu"], f"({pl['vram_gb']}/{pl['ram_gb']} GB, f {pl['pred']['f']:.3f})")
        check("balanced est. PPL cost <= 1 %", pl["est_ppl_pct"] <= 1.0, f"({pl['est_ppl_pct']:.2f} %)")
        check("prediction within E38 measured range 4.5-8 tok/s", 4.5 <= pl["pred"]["tok_s"] <= 8.0,
              f"({pl['pred']['tok_s']:.2f})")
    try:
        c80, _ = get_curve(512)
        pr = predict(mi, 10.6, 0.504, c80, 0.07, 4)
        check("measured curve (scaling_model) E38 prediction in 4.5-8", 4.5 <= pr["tok_s"] <= 8.0, f"({pr['tok_s']:.2f})")
    except Exception as e:  # noqa: BLE001
        print("  (scaling_model curve not checked:", e, ")")
    # quality modes
    ple, plf = plan(hw, mi, quality="exact", **fb), plan(hw, mi, quality="fast", **fb)
    check("exact: no skip, slower", ple["skip_tau"] is None and ple["pred"]["tok_s"] < pl["pred"]["tok_s"])
    check("fast: tau >= balanced, <= 3 %, faster", plf["skip_tau"] >= pl["skip_tau"] and plf["est_ppl_pct"] <= 3.0
          and plf["pred"]["tok_s"] >= pl["pred"]["tok_s"], f"(tau {plf['skip_tau']}, +{plf['est_ppl_pct']:.1f} %)")
    # single 8 GB pool (the dream setting): smaller cache -> quality rule lowers / disables tau
    pl8 = plan(hw, mi, pool_budget=8.0, **fb)
    check("8 GB single pool feasible", pl8["ok"], str(pl8.get("reason", "")))
    if pl8["ok"]:
        used = pl8["vram_used_gb"] + pl8["ram_used_gb"]
        check("8 GB pool respected", used <= 8.0 + 1e-9, f"(uses {used:.2f} GB)")
        check("8 GB pool slower than 8+8", pl8["pred"]["tok_s"] < pl["pred"]["tok_s"], f"({pl8['pred']['tok_s']:.2f})")
        check("small cache: balanced tau < 0.07 and <= 1 %", (pl8["skip_tau"] or 0) < 0.07 and pl8["est_ppl_pct"] <= 1.0,
              f"(tau {pl8['skip_tau']}, f {pl8['pred']['f']:.3f})")
    tiny = choose_tau(0.02, "balanced")
    check("very small cache: skip disabled", tiny[0] is None, f"({tiny[1][:60]}...)")
    plb = plan(hw, mi, ram_budget=4.0, vram_budget=6.0, **fb)
    check("separate budgets respected", plb["ok"] and plb["ram_used_gb"] <= 4.0 + 1e-9 and plb["vram_used_gb"] <= 6.0 + 1e-9,
          f"({plb.get('ram_used_gb', 0):.2f} RAM, {plb.get('vram_used_gb', 0):.2f} VRAM)")
    # platforms
    pc = plan(dict(hw, gpu=dict(gpu, kind="none", free_gb=0, total_gb=0), ram=dict(ram, avail_gb=24)), mi, **fb)
    check("no GPU -> single RAM tier, CPU forecast", pc["ok"] and pc["mode"] == "cpu" and pc["vram_gb"] == 0
          and pc["engine"] == "none-yet", f"(ram {pc.get('ram_gb')} GB, {pc.get('pred', {}).get('tok_s', 0):.2f} tok/s)")
    pm = plan(dict(hw, gpu=dict(gpu, kind="mps", free_gb=0, total_gb=0), ram=dict(ram, total_gb=16, avail_gb=12),
                   cpu=dict(cpu, arch="arm64", avx2=False, neon=True)), mi, pool_budget=10.0, **fb)
    check("Apple -> unified pool, MLX engine, same quality rule as the PC", pm["ok"] and pm["mode"] == "unified"
          and pm["engine"] == "mlx" and pm["ram_used_gb"] <= 10.0 + 1e-9, f"(cache {pm.get('ram_gb')} GB, tau {pm.get('skip_tau')})")
    pr_ = plan(dict(hw, gpu=dict(gpu, backend="rocm")), mi, **fb)
    check("ROCm GPU -> fast engine with warning", pr_["ok"] and any("ROCm" in w for w in pr_["warnings"]))
    check("busy GPU (36 MB free) -> no plan", not plan(dict(hw, gpu=dict(gpu, free_gb=0.036)), mi, **fb)["ok"])
    check("3 GB RAM available -> no plan", not plan(dict(hw, ram=dict(ram, avail_gb=3.0)), mi, **fb)["ok"])
    # disks
    pln = plan(dict(hw, disk=dict(gbps=6.0, kind="NVMe Gen4-class")), mi, **fb)
    plh = plan(dict(hw, disk=dict(gbps=0.12, gbps_qd1=0.1, qd_scaling=1.2, kind="HDD (seek-bound)")), mi, **fb)
    check("NVMe 6 GB/s faster than SATA", pln["pred"]["tok_s"] > pl["pred"]["tok_s"], f"({pln['pred']['tok_s']:.2f})")
    check("HDD slower, warned", plh["pred"]["tok_s"] < pl["pred"]["tok_s"] and any("HDD" in w for w in plh["warnings"]),
          f"({plh['pred']['tok_s']:.2f})")
    big = plan(dict(hw, ram=dict(total_gb=128, avail_gb=100), gpu=dict(gpu, free_gb=48)), mi, **fb)
    check("everything cached -> t0 ceiling, no skip needed cost", big["ok"] and abs(big["pred"]["ms"] - T0_MS) < 1e-6,
          f"({big.get('pred', {}).get('tok_s', 0):.2f} tok/s)")
    check("command line", command(pl, "M").startswith("python bench/fast_run.py") and "--cpu" in fast_run_args(pl),
          " ".join(fast_run_args(pl)))
    print(f"selftest: {'PASS' if not fails else f'{fails} FAILED'}")
    return fails == 0


# ------------------------------------------------------------------------------------------------- main ----
def get_disk(mi, no_test, sample_mb, quiet=False):
    cache = load_cache()
    key = str(Path(mi["bin"]).resolve()) if mi["bin"] else ""
    if not no_test and mi["packed"]:
        try:
            if not quiet:
                print(f"disk test: {sample_mb:g} MB of random {mi['EB'] / 1e6:.2f} MB reads (QD1 + QD8) from {mi['bin']}")
            d = probe_disk(mi["bin"], mi["EB"], sample_mb)
            cache.setdefault("disk", {})[key] = d
            save_cache(cache)
            return dict(d, source=f"measured now, {d['blobs']} blobs, direct={d['direct']}")
        except (OSError, ValueError) as e:
            print(f"  disk test failed ({e}); falling back to the cache")
    entries = cache.get("disk", {})
    if key in entries:
        d = entries[key]
        return dict(d, source=f"cached {CACHE} ({d.get('when', '?')}, {d.get('mb', 0):.0f} MB sample)")
    if entries:
        d = list(entries.values())[-1]
        return dict(d, source=f"cached {CACHE}, measured on another file ({d.get('file')})")
    return dict(gbps=0.5, source="DEFAULT 0.5 GB/s (no measurement, no cache): run once without --no-disk-test")


def autoconfig(model, budget_gb=None, ram_budget_gb=None, vram_budget_gb=None, no_disk_test=False, disk_mb=64.0,
               ram_margin=1.5, vram_margin=0.5, quality="exact", t0_ms=None, mem_test=True, verbose=True,
               vram_free_gb=None):
    mi = model_info(model)
    hw = dict(ram=probe_ram(), gpu=probe_gpu(), cpu=probe_cpu())
    if vram_free_gb is not None and hw["gpu"]["kind"] == "cuda":  # plan for an idle GPU while it is busy
        hw["gpu"] = dict(hw["gpu"], free_gb=vram_free_gb, source=hw["gpu"]["source"] + ", free OVERRIDDEN by --vram_free_gb")
    cache = load_cache()
    hw["mem"] = probe_mem_bw() if mem_test else cache.get("last_probe", {}).get("mem", {})
    hw["disk"] = get_disk(mi, no_disk_test, disk_mb, quiet=not verbose)
    cache = load_cache()
    cache["last_probe"] = dict(when=time.strftime("%Y-%m-%d %H:%M"), os=SYS, ram=hw["ram"], gpu=hw["gpu"], cpu=hw["cpu"],
                               mem=hw["mem"])
    save_cache(cache)
    pl = plan(hw, mi, ram_budget=ram_budget_gb, vram_budget=vram_budget_gb, pool_budget=budget_gb,
              ram_margin=ram_margin, vram_margin=vram_margin, quality=quality, t0_ms=t0_ms)
    if verbose:
        report(hw, mi, pl)
    return hw, mi, pl


def apply_to_args(a, quality="exact", budget_gb=None):
    """bench/fast_run.py --auto: overwrite the tier sizes and flags of an argparse namespace with the plan."""
    _, _, pl = autoconfig(a.model, budget_gb=budget_gb, no_disk_test=True, quality=quality)  # cached disk value: never benchmark implicitly
    if not pl["ok"] or pl["engine"] != "fast":
        raise SystemExit(f"--auto: no configuration for fast_run.py: {pl.get('reason') or pl['mode']}")
    a.vram_gb, a.ram_gb, a.cpu, a.skip_tau, a.runahead = pl["vram_gb"], pl["ram_gb"], pl["cpu"], pl["skip_tau"], pl["runahead"]
    a.cpu_threads = pl["cpu_threads"]
    print("--auto:", " ".join(fast_run_args(pl)), flush=True)
    return a


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m pockettitan.autoconfig", description=__doc__.split("\n")[0])
    p.add_argument("--model", help="model directory (config.json, safetensors, experts_pc.bin)")
    p.add_argument("--budget_gb", type=float, help="one pool for everything pockettitan uses (RAM + VRAM)")
    p.add_argument("--ram_budget_gb", type=float, help="cap on pockettitan's RAM use (process RSS)")
    p.add_argument("--vram_budget_gb", type=float, help="cap on pockettitan's VRAM use")
    p.add_argument("--quality", choices=["exact", "balanced", "fast"], default="exact",
                   help="exact: no skip; balanced: est. PPL within 1 %%; fast: within 3 %% (default balanced)")
    p.add_argument("--ram_margin_gb", type=float, default=1.5, help="RAM left free for the OS (default 1.5)")
    p.add_argument("--vram_margin_gb", type=float, default=0.5, help="VRAM left free (default 0.5)")
    p.add_argument("--no-disk-test", dest="no_disk_test", action="store_true", help=f"use the cached value in {CACHE}")
    p.add_argument("--disk_mb", type=float, default=64.0, help="disk test sample in MB, QD1 + QD8 (max 64)")
    p.add_argument("--no-mem-test", dest="no_mem_test", action="store_true", help="skip the 64 MB memcpy test")
    p.add_argument("--vram_free_gb", type=float, help="assume this much free VRAM (plan while the GPU is busy)")
    p.add_argument("--t0_ms", type=float, help="compute ms/token with zero disk loads (default: measured / estimated)")
    p.add_argument("--print-cmd", dest="print_cmd", action="store_true", help="print the command line to run")
    p.add_argument("--json", action="store_true", help="print the plan as JSON")
    p.add_argument("--selftest", action="store_true", help="test the planner on fake probe values and exit")
    a = p.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    if not a.model:
        p.error("--model is required (or --selftest)")
    if a.budget_gb is not None and (a.ram_budget_gb is not None or a.vram_budget_gb is not None):
        p.error("--budget_gb (one pool) excludes --ram_budget_gb / --vram_budget_gb")
    hw, mi, pl = autoconfig(a.model, a.budget_gb, a.ram_budget_gb, a.vram_budget_gb, a.no_disk_test,
                            min(64.0, a.disk_mb), a.ram_margin_gb, a.vram_margin_gb, a.quality, a.t0_ms,
                            mem_test=not a.no_mem_test, vram_free_gb=a.vram_free_gb)
    if a.json:
        print(json.dumps(dict(plan=pl, hw=hw, model=mi), indent=1, default=str))
    if a.print_cmd and pl["ok"]:
        print("\ncommand:\n  " + command(pl, a.model))
    return 0 if pl["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
