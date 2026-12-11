"""Live numbers for the web dashboard (`pockettitan serve`, page at /, numbers at /stats).

Cheap by design: the engine already keeps cumulative counters (eng.stats, eng.file.bytes_read); a snapshot copies
them, the page turns differences between two snapshots into rates. Nothing runs while no page asks. The engine
state is read from the engine's own worker thread (between two tokens), so it is never read half-updated.
GPU load and temperature come from nvidia-smi, at most once every few seconds, in a thread of its own.
Standard library only (plus torch, already loaded by the engine).
"""
import base64
import ctypes
import os
import shutil
import subprocess
import sys
import threading
import time

COUNTERS = ("tokens", "prompt_tokens", "uses", "hitA", "hitB", "missC", "skipped", "substituted", "prefetch_used", "io_wait_s",
            "host_s", "gpu_wait_s", "cpu_s",
            # Mac engine (fast_mlx): reads ahead started / evicted unused / cancelled before starting; read buffers
            "prefetch", "prefetch_wasted", "prefetch_cancelled", "slot_new", "slot_reused")


# ------------------------------------------------------------------------------------------------ memory ----
def _psutil():
    try:
        import psutil  # in the cuda and mlx extras; optional here
        return psutil
    except ImportError:
        return None


def process_memory():
    """-> dict(rss_gb, private_gb or None) of this process (Windows, Linux, macOS)."""
    ps = _psutil()
    if ps:
        m = ps.Process().memory_info()
        priv = getattr(m, "private", None)  # Windows only
        return dict(rss_gb=m.rss / 2**30, private_gb=priv / 2**30 if priv else None)
    if os.name == "nt":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + \
                       [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                       "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                       "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                                                       "PrivateUsage")]
        c = PMC()
        c.cb = ctypes.sizeof(c)
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        if psapi.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return dict(rss_gb=c.WorkingSetSize / 2**30, private_gb=c.PrivateUsage / 2**30)
        return dict(rss_gb=None, private_gb=None)
    try:
        with open("/proc/self/status") as f:
            kv = dict(line.split(":", 1) for line in f if ":" in line)
        return dict(rss_gb=int(kv["VmRSS"].split()[0]) / 2**20, private_gb=None)
    except OSError:
        try:  # macOS without psutil: current resident size from ps (KiB)
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, timeout=2)
            return dict(rss_gb=int(out.stdout.strip()) / 2**20, private_gb=None)
        except (OSError, ValueError, subprocess.SubprocessError):
            return dict(rss_gb=None, private_gb=None)


def system_memory():
    """-> dict(total_gb, avail_gb, pressure) of the machine; pressure: see memory_pressure()."""
    d = _system_memory()
    return dict(d, pressure=memory_pressure(d))


_pressure = [0.0, None]  # (time, value): macOS asks sysctl, at most every 3 s


def memory_pressure(mem=None):
    """-> "normal", "warn" (the system is short of memory: macOS compresses and swaps) or "critical", or None.
    macOS: the kernel's own level (what Activity Monitor shows); elsewhere: from the free share of the memory."""
    if sys.platform == "darwin":
        now = time.time()
        if now - _pressure[0] > 3:
            v = None
            try:
                out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True,
                                     text=True, timeout=2)
                v = {1: "normal", 2: "warn", 4: "critical"}.get(int(out.stdout.strip()))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            _pressure[:] = [now, v]
        return _pressure[1]
    mem = mem or _system_memory()
    if not mem.get("total_gb") or mem.get("avail_gb") is None:
        return None
    free = mem["avail_gb"] / mem["total_gb"]
    return "critical" if free < 0.05 else "warn" if free < 0.12 else "normal"


def _system_memory():
    ps = _psutil()
    if ps:
        v = ps.virtual_memory()
        return dict(total_gb=v.total / 2**30, avail_gb=v.available / 2**30)
    if os.name == "nt":
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                          "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                          "ullAvailExtendedVirtual")]
        m = MS()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return dict(total_gb=m.ullTotalPhys / 2**30, avail_gb=m.ullAvailPhys / 2**30)
    try:
        with open("/proc/meminfo") as f:
            kv = {l.split(":")[0]: int(l.split()[1]) for l in f}
        return dict(total_gb=kv["MemTotal"] / 2**20, avail_gb=kv.get("MemAvailable", kv["MemFree"]) / 2**20)
    except OSError:
        try:  # macOS without psutil: total only
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2)
            return dict(total_gb=int(out.stdout.strip()) / 2**30, avail_gb=None)
        except (OSError, ValueError, subprocess.SubprocessError):
            return dict(total_gb=None, avail_gb=None)


def gpu_memory():
    """-> dict(ours_gb, used_gb, total_gb): this process's GPU memory, and the whole card (CUDA). On Apple Silicon
    (MLX engine, unified memory) ours_gb is MLX's active memory, already part of the process RAM: unified=True."""
    if "mlx" in sys.modules:
        try:
            import mlx.core as mx
            act = mx.get_active_memory() if hasattr(mx, "get_active_memory") else mx.metal.get_active_memory()
            return dict(ours_gb=act / 2**30, unified=True)
        except Exception:  # noqa: BLE001
            return dict(unified=True)
    try:
        import torch
        if not torch.cuda.is_available():
            return {}
        free, total = torch.cuda.mem_get_info()
        return dict(ours_gb=torch.cuda.memory_reserved() / 2**30, used_gb=(total - free) / 2**30, total_gb=total / 2**30)
    except Exception:  # noqa: BLE001
        return {}


class GpuProbe:
    """nvidia-smi load / temperature / power, refreshed in the background at most every `every` seconds and only
    while someone asks (a call to get() starts a refresh when the value is old)."""

    def __init__(self, every=3.0):
        self.every, self.value, self.t, self.busy = every, {}, 0.0, False
        self.exe = shutil.which("nvidia-smi")
        self.lock = threading.Lock()

    def _run(self):
        try:
            out = subprocess.run([self.exe, "--query-gpu=utilization.gpu,temperature.gpu,power.draw,name",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.splitlines()[0]
            u, t, p, name = (x.strip() for x in out.split(",", 3))
            num = lambda s: float(s) if s.replace(".", "", 1).isdigit() else None  # noqa: E731  ("[N/A]")
            self.value = dict(load_pct=num(u), temp_c=num(t), power_w=num(p), name=name)
        except Exception:  # noqa: BLE001
            self.value = {}
        finally:
            self.t, self.busy = time.time(), False

    def get(self):
        if self.exe:
            with self.lock:
                if not self.busy and time.time() - self.t > self.every:
                    self.busy = True
                    threading.Thread(target=self._run, daemon=True).start()
        return self.value


# ------------------------------------------------------------------------------------------------ engine ----
def engine_snapshot(eng):
    """Counters and configuration of the engine. Run it on the engine's thread."""
    st = getattr(eng, "stats", None) or {}
    f = getattr(eng, "file", None)
    eb = getattr(eng, "EB", 0)
    n_a, n_b = getattr(eng, "nA", 0), getattr(eng, "nB", 0)
    L, E = getattr(eng, "L", 0), getattr(eng, "E", 0)
    return dict(
        at=time.time(),  # when these counters were read (the page computes rates against this clock)
        counters={k: st.get(k, 0) for k in COUNTERS} | dict(ssd_bytes=getattr(f, "bytes_read", 0)),
        config=dict(layers=L, experts=E, top_k=getattr(eng, "k", None), expert_mb=eb / 1e6,
                    slots_vram=n_a, slots_ram=n_b, slots_disk=max(0, L * E - n_a - n_b),
                    experts_vram_gb=n_a * eb / 2**30, experts_ram_gb=n_b * eb / 2**30,
                    resident_gb=getattr(eng, "resident_gb", 0) * 1e9 / 2**30,
                    skip_tau=getattr(eng, "cfg_skip_tau", getattr(eng, "skip_tau", None)),
                    prefill_tau=getattr(eng, "prefill_tau", None), sub_ranks=getattr(eng, "sub_ranks", None),
                    cpu_experts=bool(getattr(eng, "cpu", False)), max_ctx=getattr(eng, "max_ctx", None))
        | _mac_config(eng),
        tiers=dict(A=sum(1 for v in getattr(eng, "loc", {}).values() if v[0] == "A"),
                   B=sum(1 for v in getattr(eng, "loc", {}).values() if v[0] == "B")))


def _mac_config(eng):
    """What the Mac engine (fast_mlx.MacEngine) adds: one memory (no VRAM tier), hits counted apart from reads, the
    expert source, the read-ahead settings, and the expert cache's real size."""
    if not getattr(eng, "unified", False):
        return {}
    src = getattr(eng, "src", None)
    nb = len(getattr(eng, "cache", {}) or {})
    cache_b = getattr(eng, "cache_bytes", 0) if getattr(eng, "exact_slots", False) else nb * getattr(eng, "EB", 0)
    return dict(unified=True, hits_exclusive=True,
                source="GGUF (DASLab experts, " + ", ".join(sorted({p[x]["kind"] for p in src.layers for x in p})) + ")"
                if src is not None else "MLX 4-bit (experts_pc.bin)",
                expert_mb=(src.mean_bytes if src is not None else getattr(eng, "EB", 0)) / 1e6,
                experts_cached=nb, experts_ram_gb=cache_b / 2**30, cache_budget_gb=getattr(eng, "cache_gb", None),
                prefetch=bool(getattr(eng, "do_prefetch", False)), look=getattr(eng, "look", None),
                prefetch_tau=getattr(eng, "prefetch_tau", None), hc_guess=getattr(eng, "hc_guess", None),
                exact_slots=bool(getattr(eng, "exact_slots", False)))


def uses_array(eng):
    """eng.uses as a flat uint32 array of L*E counts (layer-major): 4 bytes an expert, cheap to keep as a snapshot."""
    import numpy as np
    L, E = getattr(eng, "L", 0), getattr(eng, "E", 0)
    a = np.zeros(L * E, np.uint32)
    u = dict(getattr(eng, "uses", {}))
    if u:
        k = np.array(list(u.keys()), np.int64).reshape(-1, 2)
        ok = (k[:, 0] >= 0) & (k[:, 0] < L) & (k[:, 1] >= 0) & (k[:, 1] < E)
        a[k[ok, 0] * E + k[ok, 1]] = np.fromiter(u.values(), np.uint32, len(u))[ok]
    return a


def expert_map(eng, base=None, counts=None):
    """Use and place of every expert, as two base64 byte strings of L*E values (layer-major): heat 0-255, log-scaled
    against the hottest, and tier 0 disk / 1 RAM / 2 VRAM. Heat is the number of uses since `base` (an earlier copy
    of eng.uses) when the engine counts uses, else its cache score."""
    import math
    L, E = getattr(eng, "L", 0), getattr(eng, "E", 0)
    if not L or not E:
        return None
    heat, tier = bytearray(L * E), bytearray(L * E)
    if counts is not None:  # uses in the window, already as an array (telemetry): vectorised
        import numpy as np
        c = counts.astype(np.float64)
        top = c.max(initial=0.0)
        if top > 0:
            heat = bytearray(np.minimum(255, np.round(255 * np.log1p(c) / np.log1p(top))).astype(np.uint8).tobytes())
        for (l, e), (t, _) in dict(getattr(eng, "loc", {})).items():
            if 0 <= l < L and 0 <= e < E:
                tier[l * E + e] = 2 if t == "A" else 1
        return dict(layers=L, experts=E, heat=base64.b64encode(heat).decode(), tier=base64.b64encode(tier).decode())
    uses = getattr(eng, "uses", None)
    if uses is not None and base is not None:
        score = {k: v - base.get(k, 0) for k, v in dict(uses).items()}
    else:
        score = dict(getattr(eng, "score", {}))
    loc = dict(getattr(eng, "loc", {}))
    top = max(score.values(), default=0.0)
    if top > 0:
        lt = math.log1p(top)
        for (l, e), v in score.items():
            if 0 <= l < L and 0 <= e < E and v > 0:
                heat[l * E + e] = min(255, round(255 * math.log1p(v) / lt))
    for (l, e), (t, _) in loc.items():
        if 0 <= l < L and 0 <= e < E:
            tier[l * E + e] = 2 if t == "A" else 1
    return dict(layers=L, experts=E, heat=base64.b64encode(heat).decode(), tier=base64.b64encode(tier).decode())


def platform_info():
    return dict(python=sys.version.split()[0], os=sys.platform)

# ------------------------------------------------------------------------------------------ machine health ----
_health = [0.0, None]  # (time, value): the commands below run at most every HEALTH_S seconds
HEALTH_S = 5.0


def _run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=2,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _mac_health():
    """macOS without extra permissions: thermal state (pmset -g therm), power source and low-power mode (pmset), GPU
    use (ioreg, the GPU's own "Device Utilization %")."""
    import re
    d = {}
    th = _run("pmset", "-g", "therm")
    if th:
        lim = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", th)
        warn = re.search(r"thermal warning level\s*(?:set to|=|:)?\s*(\d+)", th, re.I)
        if lim and int(lim.group(1)) < 100:
            d["thermal"] = "hot"
        elif warn and int(warn.group(1)) > 0:
            d["thermal"] = "warm"
        elif lim or "No thermal warning" in th:
            d["thermal"] = "normal"
        if lim:
            d["cpu_speed_limit"] = int(lim.group(1))
    b = _run("pmset", "-g", "batt")
    if b:
        d["power"] = "battery" if "Battery Power" in b else "plugged in" if "AC Power" in b else None
        m = re.search(r"(\d+)%", b)
        d["battery_pct"] = int(m.group(1)) if m else None
    g = _run("pmset", "-g")
    m = re.search(r"\blowpowermode\s+(\d)", g) or re.search(r"\bpowermode\s+(\d)", g)
    if m:
        d["low_power_mode"] = m.group(1) == "1"
    m = re.search(r'"Device Utilization %"\s*=\s*(\d+)', _run("ioreg", "-r", "-d", "1", "-c", "IOAccelerator"))
    if m:
        d["gpu_pct"] = int(m.group(1))
    return d


def machine_health():
    """-> dict(thermal normal|warm|hot, power battery|plugged in, battery_pct, low_power_mode, cpu_pct, gpu_pct, disk_read_b,
    disk_write_b); keys missing when this system does not say. disk_*_b are the whole machine's cumulative bytes (the
    page turns them into MB/s). Cheap: the system commands run at most every HEALTH_S seconds."""
    now = time.time()
    if _health[1] is not None and now - _health[0] < HEALTH_S:
        d = dict(_health[1])
    else:
        d = {}
        try:
            if sys.platform == "darwin":
                d = _mac_health()
        except Exception:  # noqa: BLE001  never a reason to break the dashboard
            d = {}
        ps = _psutil()
        if ps and "power" not in d:
            try:
                bat = ps.sensors_battery()
                if bat is not None:
                    d.update(power="plugged in" if bat.power_plugged else "battery", battery_pct=round(bat.percent))
            except Exception:  # noqa: BLE001
                pass
        _health[:] = [now, dict(d)]
    ps = _psutil()
    if ps:
        try:
            d["cpu_pct"] = ps.cpu_percent(None)  # since the previous call: the dashboard asks every second
            io = ps.disk_io_counters()
            if io is not None:
                d.update(disk_read_b=io.read_bytes, disk_write_b=io.write_bytes, disk_at=now)
        except Exception:  # noqa: BLE001
            pass
    return d

