"""One compact metadata snapshot per file during CLI startup. No weight buffers or mappings retained."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
import struct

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


def _array_end(data, offset, strings):
    """Walk little-endian GGUF lengths without allocating a Python object per vocabulary entry."""
    limit = len(data)
    if offset + 12 > limit:
        raise ValueError("Truncated GGUF tokenizer array header")
    count = struct.unpack_from("<Q", data, offset + 4)[0]
    pos = offset + 12
    if count > (limit - pos) // (8 if strings else 4):
        raise ValueError("Invalid GGUF tokenizer array count")
    if not strings:
        return pos + 4 * count
    length = struct.Struct("<Q").unpack_from
    for _ in range(count):
        if pos + 8 > limit:
            raise ValueError("Truncated GGUF tokenizer string length")
        pos += 8 + length(data, pos)[0]
        if pos > limit:
            raise ValueError("Truncated GGUF tokenizer string")
    return pos


def _reader(gguf, path):
    # The private reader hook is specific to this audited version. Other readers stay unchanged.
    from importlib.metadata import PackageNotFoundError, version
    base = gguf.GGUFReader
    try:
        supported = version("gguf") == "0.19.0"
    except PackageNotFoundError:
        supported = False
    if not supported or not isinstance(base, type):
        return base(path)
    kind = gguf.GGUFValueType
    # Match the complete wire prefix (key length, key, ARRAY tag and element type).
    keys = [(struct.pack("<Q", len(key)) + key + struct.pack("<II", kind.ARRAY, typ), typ) for key, typ in (
        (b"tokenizer.ggml.tokens", kind.STRING), (b"tokenizer.ggml.merges", kind.STRING),
        (b"tokenizer.ggml.token_type", kind.INT32))]

    class IndexReader(base):
        def _get_field_parts(self, orig_offs, raw_type):
            if raw_type == kind.ARRAY and self.endianess == gguf.GGUFEndian.LITTLE:
                end = int(orig_offs) + 4
                for key, typ in keys:
                    if end >= len(key) and bytes(self.data[end - len(key):end]) == key:
                        stop = _array_end(self.data, int(orig_offs), typ == kind.STRING)
                        return stop - int(orig_offs), [], [], [kind.ARRAY, typ]
            return super()._get_field_parts(orig_offs, raw_type)

    return IndexReader(path)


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
    reader = _reader(gguf, path)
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
