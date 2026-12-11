"""Text-only copy of an MLX Qwen4-Exp checkpoint (Qwen3.8-Flash-Next) in the layout of our Qwen4-MoE files.

Exact, no requantization: tensors are renamed, regrouped or concatenated, never recomputed.
- `language_model.` prefix dropped; vision tower dropped;
- *_hyper_connection.block_inject_weight rows appended to input_mix_weight_down (torch_qwen4.py expects them there);
  both must have the same bits and group size;
- the n-gram table, stored as `split_ngram_parts` equal row shards of one padded table, becomes one table per hash
  head (rows head_offsets[h] .. + prime size), as `ngram_embedding.{h}`;
- the norms in FOLD are stored as w here, 1 + w in our files (as mlx-lm's sanitize does);
- the router (mlp.gate) stays 8-bit: torch_qwen4.py / fast_qwen4.py dequantize it to fp32 for the logits.
config.json gets model_type qwen4_moe with the text_config, and the per-tensor quantization entries renamed.

python -m pockettitan.convert_qwen4_exp <src_dir> <dst_dir>
"""
import json
import math
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from pockettitan.st_reader import SafetensorsReader, STFile

SHARD = 1 << 30
# Stored as w in this layout (HF / mlx-vlm: `language_model.` prefix, `shards.{i}` n-gram names) for a 1 + w scale;
# our Qwen4 files hold 1 + w. mlx-lm's qwen4_exp/checkpoint.py sanitize() adds 1.0 to exactly these (in bf16).
FOLD = ("q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight", "hc_norm.weight",
        "norm_key.weight", "norm_query.weight", "norm_conv.weight")


def primes_from(start, count):
    out, p = [], start
    while len(out) < count:
        if p > 1 and all(p % d for d in range(2, math.isqrt(p) + 1)):
            out.append(p)
        p += 1
    return out


class Writer:
    def __init__(self, dst):
        self.dst, self.buf, self.size, self.n, self.map = dst, {}, 0, 0, {}

    def add(self, name, t):
        t = t.contiguous()
        self.buf[name] = t
        self.size += t.numel() * t.element_size()
        if self.size >= SHARD:
            self.flush()

    def flush(self):
        if self.buf:
            self.n += 1
            fn = f"model-{self.n:05d}.safetensors"
            save_file(self.buf, str(self.dst / fn), metadata={"format": "mlx"})
            self.map.update({k: fn for k in self.buf})
            self.buf, self.size = {}, 0


def main(src, dst):
    src, dst = Path(src), Path(dst)
    cfg = json.load(open(src / "config.json"))
    assert cfg["model_type"] == "qwen4_exp", cfg["model_type"]
    t = dict(cfg["text_config"])
    q = cfg.get("quantization") or cfg["quantization_config"]
    if len(t["ple_layer_ids"]) != 1:  # the prime sizes below are those of PLE layer index 0
        raise NotImplementedError(f"exactly one PLE layer is supported: {t['ple_layer_ids']}")
    dst.mkdir(parents=True, exist_ok=True)
    for old in [*dst.glob("model-*.safetensors"), *dst.glob("experts_pc.*")]:  # readers glob *.safetensors
        old.unlink()
    rd, w, t0 = SafetensorsReader(src), Writer(dst), time.time()
    files = {}

    def get(name, a=None, b=None):
        """Whole tensor, or rows a:b with one read; U32 kept as uint32."""
        fn = rd.where[name][0]
        if fn not in files:
            files[fn] = STFile(fn)
        return files[fn].get_tensor(name) if a is None else files[fn].get_slice(name)[a:b]

    defaults = {k: v for k, v in q.items() if not isinstance(v, dict)}
    qof = lambda name: {**defaults, **q.get(name, {})}
    P = "language_model."
    for k in sorted(rd.where):
        n = k[len(P):]
        if not k.startswith(P) or not n.startswith(("model.", "lm_head.")):
            continue  # vision tower, MTP head, anything else that is not the text model
        if ".ngram_embedding." in n or ".ple_embedding.ngram_heads_" in n or ".block_inject_weight." in n:
            continue  # handled below (HF's offset / size buffers are only checked)
        if ".input_mix_weight_down." in n:
            j = k.replace("input_mix_weight_down", "block_inject_weight")
            if j in rd.where:
                qa, qb = (qof(x.rsplit(".", 1)[0]) for x in (k, j))
                if qa != qb:
                    raise ValueError(f"{j}: quantized unlike {k} ({qb} vs {qa}), the rows cannot be joined")
                w.add(n, torch.cat([get(k), get(j)]))
                continue
            if ".hyper_connection_mixer." not in n:
                raise ValueError(f"{j} is missing")
        v = get(k)
        if n.endswith(FOLD):
            v = (1.0 + v.float()).to(v.dtype)  # bf16(1 + w): one rounding, as MLX's 1.0 + bf16 array
        w.add(n, v)
    # n-gram table: shards -> one table per hash head
    heads = (t["ngram_size"] - 1) * t["heads_per_ngram"]
    sizes = primes_from(t["ngram_vocab_size_base"], heads)
    lid = t["ple_layer_ids"][0]
    pe = f"{P}model.layers.{lid - 1}.ple.ple_embedding."
    base, parts = pe + "ngram_embedding.", t["split_ngram_parts"]
    for x, want in (("ngram_heads_vocab_sizes", sizes), ("ngram_heads_offsets", [sum(sizes[:h]) for h in range(heads)])):
        if pe + x in rd.where:  # HF's own buffers, when the file has them
            got = get(pe + x).tolist()
            if got != want:
                raise ValueError(f"{x}: file {got[:4]}..., computed {want[:4]}...")
    sq = {json.dumps(qof(f"{base}shards.{s}"), sort_keys=True) for s in range(parts)}
    if len(sq) != 1:
        raise ValueError(f"n-gram shards quantized differently: {sq}")
    w.flush()
    for h, size in enumerate(sizes):
        off = sum(sizes[:h])
        for x in ("weight", "scales", "biases"):
            sh = [rd.where[f"{base}shards.{s}.{x}"][4] for s in range(parts)]
            assert all(s == sh[0] for s in sh), "shards of unequal size"
            rows = sh[0][0]
            assert sum(sizes) <= rows * parts
            pieces, r = [], off
            while r < off + size:
                s, a = divmod(r, rows)
                b = min(rows, a + off + size - r)
                pieces.append(get(f"{base}shards.{s}.{x}", a, b))
                r += b - a
            w.add(f"model.layers.{lid - 1}.ple.ple_embedding.ngram_embedding.{h}.{x}", torch.cat(pieces))
        w.flush()
        print(f"  n-gram head {h + 1}/{heads} ({time.time() - t0:.0f}s)", flush=True)
    json.dump({"metadata": {}, "weight_map": w.map}, open(dst / "model.safetensors.index.json", "w"), indent=1)
    qn = {}
    for k, v in q.items():  # per-tensor entries: renamed; shards -> one entry per head; vision / MTP / inject dropped
        if not isinstance(v, dict):
            qn[k] = v
        elif k.startswith(P + "model.") or k.startswith(P + "lm_head"):
            if ".ngram_embedding.shards." in k:
                qn.setdefault("_ngram", v)
            elif ".block_inject_weight" not in k:
                qn[k[len(P):]] = v
    ng = qn.pop("_ngram", None)
    if ng:
        for h in range(heads):
            qn[f"model.layers.{lid - 1}.ple.ple_embedding.ngram_embedding.{h}"] = ng
    out = dict(model_type="qwen4_moe", architectures=["Qwen4MoeForCausalLM"], eos_token_id=cfg.get("eos_token_id"),
               quantization=qn, text_config=dict(t, model_type="qwen4_moe_text"),
               converted_from=dict(model_type="qwen4_exp", note="pockettitan/convert_qwen4_exp.py, text only, exact"))
    json.dump(out, open(dst / "config.json", "w"), indent=1)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "special_tokens_map.json",
              "vocab.json", "merges.txt"):
        if (src / f).exists():
            shutil.copy(src / f, dst / f)
    print(f"wrote {dst} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
