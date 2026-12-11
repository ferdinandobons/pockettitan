"""Repack an MLX-quantized Qwen3-MoE checkpoint into the pockettitan layout.

Output directory:
  experts.bin       every (layer, expert) as ONE contiguous, 16 KB-aligned blob:
                    gate_up.{w,s,b} | down.{w,s,b}   (layer-major order; gate and up are
                    concatenated on the output axis so one matmul computes both)
  model-resident.safetensors  everything else (attention, router, norms, embeddings, head)
  layout.json       blob size and per-component offsets/shapes/dtypes
  config.json + tokenizer files copied as is

Usage: python -m pockettitan.pack <mlx_model_dir> <out_dir>
"""
import glob
import json
import os
import shutil
import struct
import sys

import numpy as np

ALIGN = 16384
F_NOCACHE = 48  # read and write around the page cache: packing 17 GB must not evict other apps


def nocache_fd(path, flags=os.O_RDONLY, mode=0o644):
    import fcntl
    fd = os.open(path, flags, mode)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


class Tensor:
    """A tensor inside a safetensors file, read with pread (no mmap, no page cache)."""

    def __init__(self, fd, offset, dtype, shape):
        self.fd, self.offset, self.dtype, self.shape = fd, offset, np.dtype(dtype), tuple(shape)
        self.row = int(np.prod(self.shape[1:])) * self.dtype.itemsize

    def __getitem__(self, i):
        b = os.pread(self.fd, self.row, self.offset + i * self.row)
        return np.frombuffer(b, self.dtype).reshape(self.shape[1:])

    def tobytes(self):
        n = self.row * self.shape[0]
        out, got = bytearray(n), 0
        while got < n:
            chunk = os.pread(self.fd, min(64 << 20, n - got), self.offset + got)
            out[got:got + len(chunk)] = chunk
            got += len(chunk)
        return bytes(out)
PARTS = [(p, t) for p in ("gate_up", "down_proj") for t in ("weight", "scales", "biases")]
NP_DTYPE = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


class _Cat:
    """Lazy concatenation of two [E, out, in] arrays along `out`, indexed per expert."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def __getitem__(self, e):
        return np.concatenate([self.a[e], self.b[e]], axis=0)


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    cfg = json.load(open(os.path.join(src, "config.json")))
    L, E = cfg["num_hidden_layers"], cfg["num_experts"]

    tensors, fds = {}, {}  # name -> (file, data_start, info)
    for fn in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
        hdr, start = read_header(fn)
        for k, v in hdr.items():
            if k != "__metadata__":
                tensors[k] = (fn, start, v)

    def view(name):
        if ".gate_up." in name:  # virtual tensor: gate and up stacked on the output axis
            g, u = view(name.replace("gate_up", "gate_proj")), view(name.replace("gate_up", "up_proj"))
            return _Cat(g, u)
        fn, start, info = tensors[name]
        if fn not in fds:
            fds[fn] = nocache_fd(fn)
        return Tensor(fds[fn], start + info["data_offsets"][0], NP_DTYPE[info["dtype"]], info["shape"])

    # layout of one expert blob
    comps, off = [], 0
    for p, t in PARTS:
        _, _, info = tensors[f"model.layers.0.mlp.switch_mlp.{p.replace('gate_up', 'gate_proj')}.{t}"]
        shape = list(info["shape"][1:])
        if p == "gate_up":
            shape[0] *= 2
        nbytes = int(np.prod(shape)) * np.dtype(NP_DTYPE[info["dtype"]]).itemsize
        comps.append({"name": f"{p}.{t}", "offset": off, "shape": shape, "dtype": info["dtype"],
                      "nbytes": nbytes})
        off += nbytes
    blob = (off + ALIGN - 1) // ALIGN * ALIGN
    json.dump({"blob_bytes": blob, "num_layers": L, "num_experts": E, "components": comps},
              open(os.path.join(dst, "layout.json"), "w"), indent=1)
    print(f"expert blob {off} B (padded {blob}), total {L*E*blob/1e9:.2f} GB")

    with os.fdopen(nocache_fd(os.path.join(dst, "experts.bin"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC),
                   "wb", buffering=0) as out:
        for l in range(L):
            arrs = [view(f"model.layers.{l}.mlp.switch_mlp.{p}.{t}") for p, t in PARTS]
            layer_buf = bytearray()
            for e in range(E):
                buf = bytearray(blob)
                for c, a in zip(comps, arrs):
                    buf[c["offset"]:c["offset"] + c["nbytes"]] = a[e].tobytes()
                layer_buf += buf
            out.write(layer_buf)  # one 340 MB write per layer
            print(f"layer {l+1}/{L}", end="\r", flush=True)
    print()

    # resident tensors -> safetensors (raw copy of bytes, same dtypes)
    res = {k: v for k, v in tensors.items() if ".switch_mlp." not in k}
    header, cur = {}, 0
    for k, (_, _, info) in sorted(res.items()):
        n = info["data_offsets"][1] - info["data_offsets"][0]
        header[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [cur, cur + n]}
        cur += n
    hb = json.dumps(header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(os.path.join(dst, "model-resident.safetensors"), "wb") as out:
        out.write(struct.pack("<Q", len(hb)) + hb)
        for k in sorted(res):
            out.write(view(k).tobytes())
    print(f"resident {cur/1e9:.2f} GB")

    for fn in os.listdir(src):
        if fn.endswith((".json", ".txt", ".jinja", ".model")) and "safetensors" not in fn:
            shutil.copy(os.path.join(src, fn), dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
