"""Nested bit-plane expert files ("pc-blob-v2"; layout in csrc/bitplanes.c): the same bytes as experts_pc.bin, reordered
so that a contiguous prefix is a 3-bit expert and the rest upgrades it to the exact 4-bit one.

python -m pockettitan.planes <model_dir> [--back]    convert experts_pc.bin IN PLACE (v1 -> v2, or back), resumable

Crash safety: each group of experts is verified in memory (inverse == original), written with a checksum to a journal,
flushed, and only then overwritten in place. experts_pc.json says "converting" meanwhile, so the engine refuses to
load; run the same command again to finish. Needs ~1 GB of free disk.
"""
import argparse
import contextlib
import ctypes
import json
import os
import shutil
import time
import zlib
from pathlib import Path

import numpy as np

from pockettitan.cpu_ext import build

SRC = Path(__file__).parent / "csrc" / "bitplanes.c"


class Planes:
    def __init__(self, lay):
        d = ctypes.CDLL(str(build(src=SRC)))
        P, Q = ctypes.c_void_p, ctypes.c_int64
        for n, extra in (("planes_pack", []), ("planes_unpack", [ctypes.c_int]), ("planes_upgrade", [])):
            f = getattr(d, n)
            f.restype, f.argtypes = None, [P, P, Q, Q, Q, Q] + extra
            setattr(self, "_" + n, f)
        D, I = lay["hidden"], lay["inter"]
        self.c1, self.c2 = D * I, D * I // 2                       # 4-bit code bytes of gate_up [2I, D], down [D, I]
        self.s1, self.s2 = (lay["gate_up_bytes"] - self.c1) // 2, (lay["down_bytes"] - self.c2) // 2
        self.geo = (self.c1, self.s1, self.c2, self.s2)
        self.EB = lay["blob_bytes"]
        assert sum(self.geo) + self.s1 + self.s2 == self.EB and self.c1 % 8 == 0 and self.c2 % 8 == 0
        self.tail_off = (self.c1 + self.c2) // 4 * 3 + self.s1 + self.s2   # an upgrade reads [tail_off, EB)
        self.tail = self.EB - self.tail_off
        self.low = self.tail_off + self.s1 + self.s2                       # a 3-bit read is [0, low)
        self.aligned = self.low % 4096 == 0 and self.tail_off % 4096 == 0 and self.EB % 4096 == 0

    def pack(self, slot, file):
        self._planes_pack(slot, file, *self.geo)

    def unpack(self, file, slot, low):
        self._planes_unpack(file, slot, *self.geo, int(low))

    def upgrade(self, tail, slot):
        self._planes_upgrade(tail, slot, *self.geo)


def _sync(f):
    f.flush()
    os.fsync(f.fileno())


def _save(path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        _sync(f)
    if os.name == "nt":  # replace and write through: os.replace alone may be lost in a power cut
        if not ctypes.windll.kernel32.MoveFileExW(str(tmp), str(path), 1 | 8):
            raise ctypes.WinError()
    else:
        os.replace(tmp, path)
        d = os.open(path.parent, os.O_RDONLY)
        os.fsync(d)
        os.close(d)


@contextlib.contextmanager
def _lock(path):
    """One converter at a time; the OS drops the lock if the process dies."""
    with open(path, "a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("another conversion of this model is running") from None
        yield


MAGIC = {"pc-blob-v2": 0x504C414E, "pc-blob-v1": 0x504C4142}  # journal tag = the format being written


def _journal(path):
    """(first expert, converted bytes, tag) of a complete journal, else None."""
    if not path.exists():
        return None
    with open(path, "rb") as g:
        head, body = g.read(32), np.frombuffer(g.read(), dtype=np.uint8)
    if len(head) < 32:
        return None
    n, size, crc, tag = np.frombuffer(head, dtype=np.int64).tolist()
    return (n, body, tag) if size == len(body) and crc == zlib.crc32(body) else None


def convert(model, back=False, group=256, log=print):
    with _lock(Path(model) / "experts_pc.lock"):
        _convert(Path(model), back, group, log)


def _convert(model, back, group, log):
    binf, jsf, jr = model / "experts_pc.bin", model / "experts_pc.json", model / "experts_pc.journal"
    lay = json.loads(jsf.read_text())
    want, src = ("pc-blob-v1", "pc-blob-v2") if back else ("pc-blob-v2", "pc-blob-v1")
    if lay["format"] == want:
        log("already " + want)
        return
    J = _journal(jr)
    if lay["format"] == "converting" and lay["to"] != want:
        raise RuntimeError(f"an unfinished conversion to {lay['to']} exists: finish it first")
    if lay["format"] not in ("converting", src):
        raise RuntimeError(f"unknown format {lay['format']!r}")
    if J and J[2] != MAGIC[want]:
        raise RuntimeError("a journal of the opposite conversion exists: not touching the file")
    P, EB = Planes(lay), lay["blob_bytes"]
    N = lay["num_layers"] * lay["num_experts"]
    if binf.stat().st_size != N * EB:
        raise RuntimeError("experts_pc.bin has the wrong size")
    if shutil.disk_usage(model).free < group * EB + 3e9:
        raise RuntimeError("not enough free disk for the journal")
    fwd = (lambda a, b: P.unpack(a, b, 0)) if back else P.pack
    inv = P.pack if back else (lambda a, b: P.unpack(a, b, 0))
    t0 = time.time()
    with open(binf, "r+b", buffering=0) as f:  # fails here, before any change, if an engine has the file open
        if lay["format"] == src:
            lay.update(format="converting", to=want, done=0)
            _save(jsf, lay)

        def write_group(n, buf):
            f.seek(n * EB)
            mv = memoryview(buf).cast("B")
            while len(mv):
                mv = mv[f.write(mv):]
            os.fsync(f.fileno())
            lay["done"] = n + len(buf) // EB
            _save(jsf, lay)
        if J and J[0] >= lay["done"]:  # the journal also proves that every group before it is converted
            write_group(J[0], J[1])
        J = None
        while lay["done"] < N:
            n = lay["done"]
            m = min(group, N - n)
            a, b, c = np.empty(m * EB, np.uint8), np.empty(m * EB, np.uint8), np.empty(m * EB, np.uint8)
            f.seek(n * EB)
            mv = memoryview(a)
            while len(mv):
                r = f.readinto(mv)
                if not r:
                    raise OSError("short read")
                mv = mv[r:]
            for e in range(m):
                o = e * EB
                fwd(a.ctypes.data + o, b.ctypes.data + o)
                inv(b.ctypes.data + o, c.ctypes.data + o)
            if not np.array_equal(a, c):
                raise RuntimeError(f"round trip failed in experts {n}..{n + m}; this group was not overwritten")
            with open(jr, "wb") as g:
                g.write(np.array([n, m * EB, zlib.crc32(b), MAGIC[want]], dtype=np.int64).tobytes())
                g.write(b)
                _sync(g)
            write_group(n, b)
            log(f"  {lay['done']}/{N} experts ({time.time() - t0:.0f}s)", flush=True)
    jr.unlink(missing_ok=True)  # before the final state: a journal left behind would block --back
    for k in ("to", "done"):
        lay.pop(k)
    lay["format"] = want
    _save(jsf, lay)
    log("done: " + want)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--back", action="store_true")
    a = p.parse_args()
    convert(a.model, a.back)
