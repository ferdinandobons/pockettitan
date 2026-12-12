"""Scoped ownership of MLX's process-wide wired-memory limit for F1."""

import math
import platform
import threading


class WiredLimits:
    """Share identical requests. Never overwrite another active engine's setting."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active = set()
        self._limit = self._previous = None

    @staticmethod
    def _target(mx, resident_gb, cache_bytes, extra_gb):
        extra = float(extra_gb)
        if not math.isfinite(extra) or extra < 0:
            raise ValueError("PT_WIRED_EXTRA_GB must be finite and nonnegative")
        target = round(resident_gb + cache_bytes / 1e9 + extra, 3)
        version = platform.mac_ver()[0].split(".")[0]
        if not version.isdigit() or int(version) < 15:
            raise RuntimeError("F1 requires macOS 15 or newer")
        info = mx.device_info()
        size = int(target * 1e9)
        if not (0 < size <= info.get("max_recommended_working_set_size", 0)
                and size < info.get("memory_size", info.get("total_memory", 0))):
            raise ValueError("F1 limit exceeds the available device budget")
        return target, size

    def _restore_if_idle(self, mx):
        # A failed restore can outlive a failed constructor. Keep the previous
        # limit until the next successful retry, even if its owner is gone.
        if not self._active and self._limit is not None:
            mx.synchronize()
            mx.set_wired_limit(self._previous)
            self._previous = self._limit = None

    def acquire(self, mx, resident_gb, cache_bytes, extra_gb):
        target, size = (None, None) if extra_gb is None else self._target(mx, resident_gb, cache_bytes, extra_gb)
        owner = object()
        with self._lock:
            self._restore_if_idle(mx)
            if self._active:
                if size != self._limit:
                    raise RuntimeError("Another engine holds a different MLX wired limit")
            elif size is not None:
                mx.synchronize()
                self._previous = mx.set_wired_limit(size)
                self._limit = size
            self._active.add(owner)

        def release():
            with self._lock:
                self._active.discard(owner)
                self._restore_if_idle(mx)

        return target, release


limits = WiredLimits()
