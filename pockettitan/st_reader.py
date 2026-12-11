"""Whole-tensor reads from safetensors files without mmap."""
import json
from pathlib import Path

import torch


def read_full(f, buf, name):
    """Fill buf or fail: a short read (truncated shard) must not become silent zero weights."""
    mv, n = memoryview(buf), 0
    while n < len(mv):
        r = f.readinto(mv[n:])
        if not r:
            raise OSError(f"{f.name}: file ends inside tensor {name} ({n} of {len(mv)} bytes)")
        n += r


class SafetensorsReader:
    """Reads whole tensors with plain file reads (no mmap): pages go to the OS cache, not to this process's
    working set (the 80B's 43.5 GB of experts through safetensors' mmap pushed RSS to 26 GB)."""

    def __init__(self, path):
        self.where = {}
        for fn in sorted(Path(path).glob("*.safetensors")):
            with open(fn, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                hdr = json.loads(f.read(n))
            for k, v in hdr.items():
                if k != "__metadata__":
                    self.where[k] = (fn, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0],
                                     v["dtype"], v["shape"])

    def get(self, name):
        fn, off, size, dt, shape = self.where[name]
        buf = bytearray(size)
        with open(fn, "rb", buffering=0) as f:
            f.seek(off)
            read_full(f, buf, name)
        t = torch.frombuffer(buf, dtype={"U32": torch.int32, "BF16": torch.bfloat16, "F16": torch.float16,
                                         "F32": torch.float32, "I64": torch.int64, "I32": torch.int32,
                                         "U8": torch.uint8}[dt])
        return t.view(shape)


_DT = {"U32": torch.uint32, "I32": torch.int32, "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
       "U8": torch.uint8, "I8": torch.int8, "I64": torch.int64}


class _Slice:
    def __init__(self, f, name):
        self.f, self.name = f, name

    def __getitem__(self, i):
        """Row i, or rows a:b (step 1), of the first dim, read with one pread."""
        fn, off, size, dt, shape = self.f.where[self.name]
        row = size // shape[0]
        if isinstance(i, slice):
            a, b, st = i.indices(shape[0])
            assert st == 1
            out = [b - a]
        else:
            a, b, out = int(i), int(i) + 1, []
        buf = bytearray(row * (b - a))
        with open(fn, "rb", buffering=0) as fh:
            fh.seek(off + a * row)
            read_full(fh, buf, self.name)
        return torch.frombuffer(buf, dtype=_DT[dt]).view(out + list(shape[1:]))


class STFile:
    """Drop-in for the parts of safetensors.safe_open(..., framework="pt") we use (keys, get_tensor,
    get_slice(name)[i]) with plain reads. Why: on Windows safe_open maps the file copy-on-write, which charges
    the WHOLE file to the process commit (measured: opening the 80B's shards = 30.8 GB private commit before any
    read). Long runs then grew the pagefile to 64 GB and ate the disk. Plain reads charge only what is read."""

    def __init__(self, fn):
        self.fn = Path(fn)
        with open(fn, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(n))
        self.where = {k: (self.fn, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0],
                          v["dtype"], v["shape"]) for k, v in hdr.items() if k != "__metadata__"}

    def keys(self):
        return list(self.where)

    def get_tensor(self, name):
        fn, off, size, dt, shape = self.where[name]
        buf = bytearray(size)
        with open(fn, "rb", buffering=0) as f:
            f.seek(off)
            read_full(f, buf, name)
        return torch.frombuffer(buf, dtype=_DT[dt]).view(shape)

    def get_slice(self, name):
        return _Slice(self, name)


def st_open(fn, framework="pt", device="cpu"):
    assert framework == "pt" and device == "cpu"
    return STFile(fn)
