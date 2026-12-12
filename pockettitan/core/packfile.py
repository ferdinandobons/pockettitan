"""The expert file experts_pc.bin (format pc-blob-v1), written straight from the MLX 4-bit safetensors: numpy-free and
torch-free, so every system packs the same bytes the same way. One file for Windows, Linux and macOS.

Blob of one expert: gate w | up w | gate s | up s | gate b | up b | down w | down s | down b (bytes as in the checkpoint).
"""
import json
import re

from pockettitan.model_config import expert_group_size


def layout(cfg):
    """Sizes and format of one expert blob."""
    I, D, gs = cfg["moe_intermediate_size"], cfg["hidden_size"], expert_group_size(cfg)
    bb = lambda o, i: o * i * 4 // 8 + 2 * o * (i // gs) * 2  # noqa: E731  (kernels.blob_bytes, 4 bits)
    gu, dn = bb(2 * I, D), bb(D, I)
    lay = dict(gate_up_bytes=gu, down_bytes=dn, blob_bytes=gu + dn, num_layers=cfg["num_hidden_layers"],
               num_experts=cfg["num_experts"], hidden=D, inter=I, format="pc-blob-v1", direct_io_ok=(gu + dn) % 4096 == 0)
    if gs != 64:
        lay["group_size"] = gs
    return lay

# any prefix (model., language_model.model., ...): Qwen4 checkpoints nest the text model
EXPERT = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.switch_mlp\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$")


def header(fn):
    with open(fn, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return n, json.loads(f.read(n))


def places(cfg, lay):
    """(proj, part) -> byte offset inside one expert blob, as pack_pc.py lays it out (4 bits)."""
    I, D, gs = cfg["moe_intermediate_size"], cfg["hidden_size"], expert_group_size(cfg)
    wg, sg = I * D // 2, I * (D // gs) * 2       # gate (and up): I rows x D inputs
    wd, sd = D * I // 2, D * (I // gs) * 2       # down: D rows x I inputs
    gu = lay["gate_up_bytes"]
    assert gu == 2 * wg + 4 * sg and lay["blob_bytes"] == gu + wd + 2 * sd, "layout mismatch"
    return {("gate_proj", "weight"): (0, wg), ("up_proj", "weight"): (wg, wg),
            ("gate_proj", "scales"): (2 * wg, sg), ("up_proj", "scales"): (2 * wg + sg, sg),
            ("gate_proj", "biases"): (2 * wg + 2 * sg, sg), ("up_proj", "biases"): (2 * wg + 3 * sg, sg),
            ("down_proj", "weight"): (gu, wd), ("down_proj", "scales"): (gu + wd, sd),
            ("down_proj", "biases"): (gu + wd + sd, sd)}


def copy_experts(shard, out, cfg, lay, where, check=None):
    """Copy every expert tensor of `shard` into the open packed file `out` (or compare with it when check is a
    list of (layer, expert) to test). Returns the names copied."""
    n, hdr = header(shard)
    E, EB = lay["num_experts"], lay["blob_bytes"]
    done = []
    with open(shard, "rb", buffering=0) as f:
        for name, v in hdr.items():
            m = EXPERT.search(name)
            if not m:
                continue
            l, proj, part = int(m.group(1)), m.group(2), m.group(3)
            inner, size = where[(proj, part)]
            a, b = v["data_offsets"]
            assert v["shape"][0] == E and (b - a) == E * size, (name, v["shape"], b - a, E * size)
            todo = check if check is not None else [(l, e) for e in range(E)]
            for ll, e in todo:
                if ll != l:
                    continue
                f.seek(8 + n + a + e * size)
                buf = f.read(size)
                assert len(buf) == size
                out.seek((l * E + e) * EB + inner)
                if check is None:
                    out.write(buf)
                elif out.read(size) != buf:
                    raise AssertionError(f"mismatch in {name} expert {e}")
            done.append(name)
    return done




def pack(src, dst, log=print):
    """Write experts_pc.bin (dst) and its .json from the checkpoint in src; returns the layout."""
    import time
    from pathlib import Path
    from pockettitan.model_config import flatten_config
    src, dst = Path(src), Path(dst)
    cfg = flatten_config(json.loads((src / "config.json").read_text(encoding="utf-8")))
    lay = layout(cfg)
    where = places(cfg, lay)
    L, E, EB = lay["num_layers"], lay["num_experts"], lay["blob_bytes"]
    t0, names = time.time(), set()
    with open(dst, "wb") as out:
        out.truncate(L * E * EB)
        for shard in sorted(src.glob("*.safetensors")):
            names.update(copy_experts(shard, out, cfg, lay, where))
            if log:
                log(f"  {shard.name}: {len(names)}/{9 * L} expert tensors ({time.time() - t0:.0f}s)")
    if len(names) != 9 * L:
        raise ValueError(f"{src}: found {len(names)} expert tensors, expected {9 * L} (incomplete checkpoint?)")
    dst.with_suffix(".json").write_text(json.dumps(lay, indent=1), encoding="utf-8")
    return lay
