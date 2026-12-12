"""One compact metadata snapshot per file during CLI startup. No weight buffers or mappings retained."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os

_current = ContextVar("gguf_load", default=None)


@contextmanager
def loading():
    if _current.get() is not None:
        yield
        return
    token = _current.set({})
    try:
        yield
    finally:
        _current.reset(token)


@dataclass(frozen=True)
class Tensor:
    name: str
    data_offset: int
    n_bytes: int
    shape: tuple
    tensor_type: object


@dataclass(frozen=True)
class Index:
    tensors: tuple
    heads: tuple | None


def _identity(path):
    st = os.stat(path)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def read(path):
    import gguf
    cache = _current.get()
    path = os.fspath(path)
    key = _identity(path)
    if cache is not None and path in cache:
        previous, data = cache[path]
        if previous != key:
            raise OSError("GGUF changed during startup. Retry when the download finishes.")
        return data
    reader = gguf.GGUFReader(path)
    tensors = tuple(Tensor(t.name, int(t.data_offset), int(t.n_bytes), tuple(map(int, t.shape)), t.tensor_type)
                    for t in reader.tensors)
    meta = {}
    for k, v in reader.fields.items():
        for name in ("head_offsets", "head_vocab_sizes"):
            if k.endswith(".ple." + name):
                meta[name] = [int(x) for x in v.contents()]
    if _identity(path) != key:
        raise OSError("GGUF changed while reading its header.")
    data = Index(tensors, (meta["head_offsets"], meta["head_vocab_sizes"]) if len(meta) == 2 else None)
    if cache is not None:
        cache[path] = key, data
    return data
