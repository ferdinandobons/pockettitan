"""Working-set trim (Windows): after warm-up, give back the pages the engine touched once and never again.

The 80B at 8 GiB total grows ~630 MB of RSS during its first answer (CUDA kernel images read out of the cuBLAS / torch DLLs,
Triton and graph set-up), on top of ~500 MB touched by `import torch`. Most of it is clean, file-backed and never touched
again. EmptyWorkingSet hands all of it back; the pages still in use come back with a soft fault. The RAM expert tier must
not be trimmed (its dirty pages would go to the page file), so it is locked first with VirtualLock, which needs a minimum
working set at least as large (SetProcessWorkingSetSizeEx: allowed to ordinary users).

    from pockettitan.wsmem import lock_and_trim
    info = lock_and_trim([(ptr, nbytes), ...])  # -> dict(locked_mb, rss_before_mb, rss_after_mb) or dict(error=...)
"""
import ctypes
import os
import sys

QUOTA_LIMITS_HARDWS_MIN_DISABLE, QUOTA_LIMITS_HARDWS_MAX_DISABLE = 0x2, 0x8


def _rss():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20)
    except Exception:  # noqa: BLE001
        return None


def lock_and_trim(regions, extra_mb=1024):
    """Lock `regions` (ptr, nbytes) in RAM, then trim the rest of the working set. Windows only; else no-op."""
    if sys.platform != "win32" or os.environ.get("POCKETTITAN_TRIM", "1") == "0":
        return dict(error="not available")
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32]
    k32.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
    h = k32.GetCurrentProcess()
    total = sum(n for _, n in regions)
    before = _rss()
    if not regions:  # nothing to keep: trim only, working-set limits untouched
        if not psapi.EmptyWorkingSet(h):
            return dict(error=f"EmptyWorkingSet failed ({ctypes.get_last_error()})")
        return dict(locked_mb=0, rss_before_mb=before, rss_after_mb=_rss())
    lo = total + extra_mb * 2**20
    old_lo, old_hi, old_fl = ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_uint32()
    k32.GetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 3
    k32.GetProcessWorkingSetSizeEx(h, ctypes.byref(old_lo), ctypes.byref(old_hi), ctypes.byref(old_fl))
    if not k32.SetProcessWorkingSetSizeEx(h, lo, lo + 4 * 2**30, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE):
        return dict(error=f"SetProcessWorkingSetSizeEx failed ({ctypes.get_last_error()})")
    k32.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    done = []
    for p, n in regions:
        if not k32.VirtualLock(ctypes.c_void_p(p), n):
            err = ctypes.get_last_error()
            for q, m in done:  # undo: nothing stays locked, the working-set limits go back to the defaults
                k32.VirtualUnlock(ctypes.c_void_p(q), m)
            k32.SetProcessWorkingSetSizeEx(h, old_lo.value, old_hi.value, old_fl.value)  # (-1, -1) would trim instead
            return dict(error=f"VirtualLock failed ({err}): nothing locked, nothing trimmed")
        done.append((p, n))
    if not psapi.EmptyWorkingSet(h):
        return dict(error=f"EmptyWorkingSet failed ({ctypes.get_last_error()})")
    return dict(locked_mb=round(total / 2**20), rss_before_mb=before, rss_after_mb=_rss())
