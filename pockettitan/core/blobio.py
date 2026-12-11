"""Positioned whole-blob reads of experts_pc.bin into raw memory addresses (any OS, no torch). Moved from tiers.py."""
import ctypes
import heapq
import os
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor

SYS = platform.system()


class BlobFile:
    """Positioned reads of whole blobs into raw (pinned) memory addresses, thread-safe, any OS."""

    def __init__(self, path, direct=True, threads=8, sched=None):
        self.path, self.direct = str(path), direct
        self.local = threading.local()
        # MOE_IO_SCHED=N (N > 0): one priority queue served by N reader threads, earliest-needed layer first,
        # demand reads before prefetches of the same layer (docs/PERF_AUDIT.md P1). Default: two pools.
        self.sched = int(os.environ.get("MOE_IO_SCHED", "0")) if sched is None else int(sched)
        if self.sched:
            self.pq, self.cv, self.seq, self.stop = [], threading.Condition(), 0, False
            self.workers = [threading.Thread(target=self._serve, daemon=True) for _ in range(self.sched)]
            for t in self.workers:
                t.start()
        self.pool = ThreadPoolExecutor(threads)          # prefetches
        self.urgent = ThreadPoolExecutor(threads)        # demand reads: never queued behind prefetches
        self.bytes_read = 0
        self.active, self.busy_s, self._busy_t0 = 0, 0.0, 0.0  # disk busy: wall time with >= 1 read running
        self.lock = threading.Lock()
        self.handles = []
        if SYS == "Windows":
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateFileW.restype = wintypes.HANDLE
            k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
            k32.ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                                     ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
            self.k32, self.wt = k32, wintypes

            class OVL(ctypes.Structure):
                _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                            ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]
            self.OVL = OVL

    def _handle(self):
        h = getattr(self.local, "h", None)
        if h is not None:
            return h
        if SYS == "Windows":
            flags = 0x20000000 if self.direct else 0x10000000  # NO_BUFFERING | RANDOM_ACCESS
            h = self.k32.CreateFileW(self.path, 0x80000000, 1, None, 3, flags, None)
            if h in (None, ctypes.c_void_p(-1).value):
                raise OSError(ctypes.get_last_error())
        else:
            fl = os.O_RDONLY | (getattr(os, "O_DIRECT", 0) if self.direct and SYS == "Linux" else 0)
            h = os.open(self.path, fl)
            if self.direct and SYS == "Darwin":
                import fcntl
                fcntl.fcntl(h, 48, 1)  # F_NOCACHE
        self.local.h = h
        with self.lock:
            self.handles.append(h)
        return h

    def busy(self):
        """Seconds so far with at least one read running (the open interval included).
        An upper bound: a read's end is stamped once its thread holds the GIL again, up to one switch interval
        (sys.setswitchinterval, 5 ms by default) after the bytes arrived if the main thread is running Python."""
        with self.lock:
            return self.busy_s + (time.perf_counter() - self._busy_t0 if self.active else 0.0)

    def _read(self, addr, size, off):
        with self.lock:
            if not self.active:
                self._busy_t0 = time.perf_counter()
            self.active += 1
        ok = False
        try:
            self._read1(addr, size, off)
            ok = True
        finally:
            with self.lock:
                self.active -= 1
                if not self.active:
                    self.busy_s += time.perf_counter() - self._busy_t0
                if ok:
                    self.bytes_read += size

    def _read1(self, addr, size, off):
        h = self._handle()
        if SYS == "Windows":
            o = self.OVL(Offset=off & 0xFFFFFFFF, OffsetHigh=off >> 32)
            n = self.wt.DWORD()
            if not self.k32.ReadFile(h, ctypes.c_void_p(addr), size, ctypes.byref(n), ctypes.byref(o)):
                raise OSError(ctypes.get_last_error())
            if n.value != size:
                raise OSError(f"short read: {n.value} of {size} bytes at {off}")
        else:
            buf = (ctypes.c_char * size).from_address(addr)
            n = os.preadv(h, [memoryview(buf).cast("B")], off)
            if n != size:
                raise OSError(f"short read: {n} of {size} bytes at {off}")

    def close(self):
        """Close every handle (Windows cannot delete an open file)."""
        if self.sched:
            with self.cv:
                self.stop = True
                for _, fut, _ in self.pq:  # reads not started are not made (a waiter gets CancelledError, never hangs)
                    fut.cancel()
                self.pq = []
                self.cv.notify_all()
            for t in self.workers:
                t.join()
        self.pool.shutdown(wait=True)
        self.urgent.shutdown(wait=True)
        for h in self.handles:
            self.k32.CloseHandle(h) if SYS == "Windows" else os.close(h)
        self.handles = []

    def _serve(self):
        while True:
            with self.cv:
                while not self.pq and not self.stop:
                    self.cv.wait()
                if self.stop and not self.pq:
                    return
                _, fut, args = heapq.heappop(self.pq)
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(args[0](*args[1:]))
                except BaseException as e:  # noqa: BLE001
                    fut.set_exception(e)

    def scratch(self, size):
        """Address of a 4096-aligned buffer owned by the calling reader thread."""
        b = getattr(self.local, "buf", None)
        if b is None or len(b) < size + 4096:
            b = self.local.buf = ctypes.create_string_buffer(size + 4096)
        a = ctypes.addressof(b)
        return a + (-a) % 4096

    events = None  # C3 traces: a list -> one row per read [t_enqueue, t_start, t_end, bytes, offset, class] (ns)

    def submit(self, addr, size, off, urgent=False, layer=0, fn=None, prio=None):
        """Queue fn(addr, size, off) (default: a plain read) on a reader thread."""
        fn = fn or self._read
        if self.events is not None:
            # a row whose t_start stays 0 was cancelled while queued (a part queued again is a new row)
            ev = [time.perf_counter_ns(), 0, 0, size, off, prio if prio is not None else (0 if urgent else 1)]
            self.events.append(ev)
            inner = fn

            def fn(*a, ev=ev, inner=inner):  # the read, timed on its reader thread
                ev[1] = time.perf_counter_ns()
                try:
                    return inner(*a)
                finally:
                    ev[2] = time.perf_counter_ns()
        if not self.sched:
            return (self.urgent if urgent else self.pool).submit(fn, addr, size, off)
        from concurrent.futures import Future
        fut = Future()
        with self.cv:
            if self.stop:  # no reader thread is left to serve it: result() would wait for ever
                raise RuntimeError("BlobFile is closed")
            self.seq += 1
            # prio (point 7: 0 demand, 1 sure guess, 2 weak guess) orders by class first, then by layer
            key = (layer, 0 if urgent else 1, self.seq) if prio is None else (prio, layer, self.seq)
            heapq.heappush(self.pq, (key, fut, (fn, addr, size, off)))
            self.cv.notify()
        return fut


def read_expert(file, planes, addr, key, E, EB, low=False, **kw):
    """Queue the read of expert key = (layer, expert) of experts_pc.bin into `addr` in the plain (pc-blob-v1) slot layout.
    planes: a pockettitan.planes.Planes for a pc-blob-v2 file (else None); low: its 3-bit prefix only. -> future.
    Shared by every backend."""
    off = (key[0] * E + key[1]) * EB
    if planes is None:
        return file.submit(addr, EB, off, **kw)

    def read(addr, size, off):  # on a reader thread: file layout -> its scratch buffer -> slot layout
        b = file.scratch(EB)
        file._read(b, size, off)
        planes.unpack(b, addr, low)
    return file.submit(addr, planes.low if low else EB, off, fn=read, **kw)
