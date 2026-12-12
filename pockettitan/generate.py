"""Text generation on top of the engines: checks, configuration, loading, sampling, streaming.

Standard library only at import time (numpy / transformers / torch / MLX are imported when a model is loaded), so
`pockettitan --help` and `pockettitan doctor` run anywhere.

An engine here is any object with the methods of pockettitan.fast.FastMoE that Session calls:
    reset()  reset_all()  prefill(ids) -> h  step(token) -> h  logits(h) -> 1-D array  update_cache()  close()
"""
import contextlib
import dataclasses
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path

from pockettitan import autoconfig as ac
from pockettitan import promptstore

DEFAULT_CTX, MIN_CTX, MAX_CTX = 2048, 256, 262144
AUTO_CTX, AUTO_CTX_SHARE, AUTO_CTX_MAX = 0, 0.15, 65536
AUTO_CTX_VRAM_SHARE = 0.25  # PC: the KV cache is in VRAM; at most this share of it  # --max-ctx auto: KV cache <= 15 % of the memory
# M-PFX: states of other conversations kept aside (an agent's short side requests - titles, summaries - would else
# replace its main conversation, which then is read again: 4-5 min at 14k tokens). Each costs its attention keys and
# values (Qwen4-35B: ~13 KB per token at 8 bits) plus its recurrent state and checkpoints (~60 MB each).
PFX_SLOTS = int(os.environ.get("POCKETTITAN_PREFIX_SLOTS", "2"))   # conversations kept, the active one included
PFX_PARK_GB = float(os.environ.get("POCKETTITAN_PREFIX_PARK_GB", "0.6"))  # at most this much kept aside
PFX_PARK_MIN = 1024  # shorter states are read again quickly: not kept
ENGINE_LOG = True  # the engine's loading messages on stderr (the terminal chat turns them off unless --verbose)
PT_CLEAR_CHUNK = os.environ.get("PT_CLEAR_CHUNK", "1") == "1"  # M-RAM6 2 (default since batch 3)
PT_DROP_LOGITS = os.environ.get("PT_DROP_LOGITS", "1") == "1"  # M-RAM6 1 (0: as before, for the A/B)
CKPT_MAX, CKPT_MIN = 2, 64  # recurrent-state checkpoints kept (80B: ~80 MB of RAM each); prompts shorter than this: none
PREFIX_CHECKPOINT_BYTES = 80 * 2**20  # A5: one extra recurrent snapshot per session, including parked states


class UserError(Exception):
    """A problem the user can fix; shown without a traceback (HTTP 400 in the server)."""


class ContextOverflow(UserError):
    pass


def brief(e):
    """One line for an unexpected exception."""
    msg = " ".join(str(e).split())
    msg = f"{type(e).__name__}: {msg[:300]}{'...' if len(msg) > 300 else ''}" if msg else type(e).__name__
    return msg + (" (out of GPU memory: use a smaller --vram-gb or --max-ctx)" if "OutOfMemory" in type(e).__name__ else "")


# --------------------------------------------------------------------------------------------- platform checks ----
def torch_build():
    """None if torch is not installed, else dict(version, cuda, hip), read from its version.py without importing it."""
    spec = find_spec("torch")
    if spec is None or not spec.origin:
        return None
    try:
        txt = (Path(spec.origin).parent / "version.py").read_text()
    except OSError:
        return dict(version="?", cuda=None, hip=None)

    def get(k):
        m = re.search(rf"^{k}(?:\s*:[^=]+)?\s*=\s*['\"]([^'\"]*)['\"]", txt, re.M)
        return m.group(1) if m else None
    return dict(version=get("__version__") or "?", cuda=get("cuda"), hip=get("hip"))


def probe_hw():
    """RAM, GPU, CPU (no benchmark). A broken driver or torch install must not break `doctor`."""
    try:
        gpu = ac.probe_gpu()
    except Exception as e:  # noqa: BLE001
        gpu = dict(kind="none", name="", free_gb=0.0, total_gb=0.0, count=0, source="none",
                   note=f"GPU probe failed: {type(e).__name__}: {e}")
    return dict(ram=ac.probe_ram(), gpu=gpu, cpu=ac.probe_cpu(), mem={})


def compiler_problem(system):
    """Why pockettitan/csrc/moe_cpu.c cannot be built here, or None."""
    from pockettitan import cpu_ext
    if not cpu_ext.SRC.exists():
        return f"{cpu_ext.SRC} is missing (broken install)"
    if cpu_ext.lib_path(sysname=system).exists():
        return None
    if system == "Windows":
        try:
            cpu_ext._vcvars()
        except (RuntimeError, OSError) as e:
            return str(e)
    elif not any(shutil.which(c) for c in ("cc", "gcc", "clang")):
        return "no C compiler found (install gcc or clang with OpenMP)"
    where = cpu_ext.OUT if cpu_ext.OUT.exists() else cpu_ext.OUT.parent
    if not os.access(where, os.W_OK):
        return f"cannot write the compiled CPU kernel to {cpu_ext.OUT} (use a virtual environment)"
    return None


def check_platform(hw, system=None, machine=None, torch_info="probe", has=None, compiler=compiler_problem):
    """-> dict(engine "fast" | "mlx" | None, status "tested" | "untested" | "unsupported", problems, notes).
    The keyword arguments replace the probes in tests."""
    system, machine = system or platform.system(), (machine or platform.machine()).lower()
    has = has or (lambda n: find_spec(n) is not None)
    problems, hard, notes = [], [], []  # hard: cannot be fixed by installing something
    if system == "Darwin":
        if machine != "arm64":
            return dict(engine=None, status="unsupported", notes=[],
                        problems=["Intel Macs have no engine (the CUDA engine needs NVIDIA, MLX needs Apple Silicon)"])
        miss = [m for m in ("mlx", "mlx_lm", "transformers", "numpy") if not has(m)]
        if miss:
            problems.append(f"missing Python packages: {', '.join(miss)} (pip install \"pockettitan[mlx]\")")
        # tested on an 8 GB Apple Silicon Mac: run, chat and serve give the benchmark's tokens (M-USE, 2026-12-11)
        notes.append("Apple Silicon: MLX engine on the shared core (same expert file and strategies as the PC; no runahead)")
        return dict(engine="mlx", status="tested", problems=problems, notes=notes)
    if system not in ("Windows", "Linux"):
        return dict(engine=None, status="unsupported", problems=[f"no engine for {system}"], notes=[])
    gpu, cpu = hw["gpu"], hw["cpu"]
    ti = torch_build() if torch_info == "probe" else torch_info
    if gpu["kind"] != "cuda":
        hard.append("no NVIDIA GPU found: the engine needs CUDA and there is no CPU-only engine"
                        + (f" ({gpu['note']})" if gpu.get("note") else ""))
    elif gpu.get("backend") == "rocm":
        hard.append("AMD GPU (ROCm): not supported (the engine calls the CUDA runtime library directly)")
    if machine not in ("amd64", "x86_64"):
        hard.append(f"CPU architecture {machine}: only x86-64 is supported")
    elif system == "Windows" and not cpu["avx2"]:
        hard.append("the CPU has no AVX2: the Windows CPU kernel is compiled for AVX2")
    miss = [m for m in ("triton", "transformers", "jinja2", "numpy") if not has(m)]
    if ti is None:
        miss.insert(0, "torch")
    elif not ti["cuda"]:
        problems.append(f"torch {ti['version']} is not a CUDA build: install one from https://pytorch.org "
                        "(on Windows, PyPI's torch is CPU-only)")
    if miss:
        problems.append(f"missing Python packages: {', '.join(miss)} (pip install \"pockettitan[cuda]\")")
    c = compiler(system)
    if c:
        problems.append(f"CPU expert kernel: {c}")
    if system == "Linux":
        notes.append("Linux + NVIDIA: the code path exists but has never been run")
    status = "unsupported" if hard else ("tested" if system == "Windows" else "untested")
    return dict(engine=None if hard else "fast", status=status, problems=hard + problems, notes=notes)


# ------------------------------------------------------------------------------------------------ model checks ----
NEED = ("num_hidden_layers", "num_experts", "num_experts_per_tok", "num_attention_heads", "num_key_value_heads",
        "head_dim", "hidden_size", "moe_intermediate_size", "rms_norm_eps", "rope_theta")


def _read_json(p):
    try:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise UserError(f"cannot read {p}: {e}") from None
    if not isinstance(d, dict):
        raise UserError(f"{p}: not a JSON object")
    return d


def blob_bytes(cfg):
    """Bytes of one packed expert: 3 matrices, 4-bit codes + bf16 scale and bias per group (kernels.py)."""
    from pockettitan.model_config import expert_group_size
    n = cfg["hidden_size"] * cfg["moe_intermediate_size"] * 3
    return n // 2 + n // expert_group_size(cfg) * 4


def _tensor_names(p):
    """(names, missing shard files) of a safetensors checkpoint, from the index or the file headers."""
    idx = p / "model.safetensors.index.json"
    if idx.exists():
        wm = _read_json(idx).get("weight_map", {})
        return set(wm), sorted(f for f in set(wm.values()) if not (p / f).exists())
    names = set()
    for fn in p.glob("*.safetensors"):
        with open(fn, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n > 100 << 20:
                raise UserError(f"{fn}: not a safetensors file")
            try:
                names |= set(json.loads(f.read(n)))
            except ValueError:
                raise UserError(f"{fn}: not a safetensors file") from None
    return names, []


def check_model(path, engine="fast"):
    """-> dict(cfg, problems (cannot run), unpacked (why it must be packed first, or None), path, id)."""
    p = Path(path)
    if p.is_file():
        raise UserError(f"{p} is a file: for GGUF use the Qwen4 GSQ folder containing gsq.json, or select an MLX checkpoint directory")
    if not (p / "config.json").exists():
        raise UserError(f"{p}: no config.json (select the Qwen4 GSQ model folder or an MLX checkpoint directory)")
    cfg = _read_json(p / "config.json")
    if (p / GSQ_MANIFEST).exists():
        return _check_gsq(p, cfg, engine)
    problems, unpacked = [], None
    try:
        from pockettitan.model_config import flatten_config
        cfg = flatten_config(cfg)
    except ValueError as e:
        problems.append(str(e))
    mt, ok = cfg.get("model_type"), ("qwen3_moe", "qwen3_next", "qwen4_moe")  # Qwen4 on the Mac: pockettitan/mlx_qwen4.py
    if mt in DENSE_TYPES:
        return _check_dense(p, cfg, engine, problems)
    if mt not in ok:
        problems.append(f"model_type {mt!r} is not supported by the {engine} engine (supported: {', '.join(ok)})")
        return dict(cfg=cfg, problems=problems, unpacked=None, path=p, id=p.resolve().name)
    miss = [k for k in NEED if not isinstance(cfg.get(k), (int, float)) or cfg[k] <= 0]
    if miss:
        problems.append(f"config.json: missing or invalid {', '.join(miss)}")
    q = cfg.get("quantization")
    if not isinstance(q, dict):
        problems.append("not quantized: an MLX 4-bit checkpoint is required")
    else:
        groups = (32, 64)  # the kernels of both engines take 32 or 64
        if q.get("bits") != 4 or q.get("group_size") not in groups or q.get("mode", "affine") != "affine":
            problems.append(f"quantization must be 4-bit affine with group size {' or '.join(map(str, groups))} "
                            f"(found {q.get('bits')} bits, group {q.get('group_size')}, {q.get('mode', 'affine')})")
        bad = [k for k, v in q.items() if isinstance(v, dict) and
               (v.get("group_size", q.get("group_size")) not in groups or (".switch_mlp." in k and v.get("bits", 4) != 4))]
        if bad:
            problems.append(f"unsupported per-layer quantization, e.g. {bad[0]}")
    if cfg.get("mlp_only_layers") or cfg.get("decoder_sparse_step", 1) != 1:
        problems.append("models with some dense (non-MoE) layers are not supported")
    if engine == "fast" and cfg.get("tie_word_embeddings"):
        problems.append("tied embeddings are not supported")
    if cfg.get("rope_scaling"):
        problems.append("rope_scaling is not supported")
    names, gone = _tensor_names(p)
    if gone:
        problems.append(f"{len(gone)} checkpoint file(s) missing, e.g. {gone[0]} (incomplete download?)")
    slim = (p / "experts_pc.json").exists() and (p / ".slim_state.json").exists()  # bench/fetch_slim.py: experts only packed
    if not names:
        problems.append("no safetensors weights found")
    elif not slim and not any(".switch_mlp." in n for n in names):
        problems.append("not an MLX-format MoE checkpoint (no `switch_mlp` tensors; plain Hugging Face weights "
                        "must be converted to MLX 4-bit first)")
    if not any((p / f).exists() for f in ("tokenizer.json", "tokenizer_config.json")):
        problems.append("no tokenizer files")
    if not problems:
        unpacked = _pack_state(p, cfg, engine)
    return dict(cfg=cfg, problems=problems, unpacked=unpacked, path=p, id=p.resolve().name)


GSQ_MANIFEST = "gsq.json"  # M-USE: {"gguf": ..., "ngram_gguf": ...}, paths absolute or relative to the model directory


def gsq_files(p):
    """The GGUF files a GSQ model directory names in gsq.json -> dict(gguf=Path, ngram_gguf=Path or None)."""
    man = _read_json(Path(p) / GSQ_MANIFEST)
    if not isinstance(man, dict) or not man.get("gguf"):
        raise UserError(f"{Path(p) / GSQ_MANIFEST}: needs a \"gguf\" entry (the GSQ GGUF file)")
    f = lambda v: None if not v else (Path(v).expanduser() if Path(v).expanduser().is_absolute() else Path(p) / v)  # noqa: E731
    return dict(gguf=f(man["gguf"]), ngram_gguf=f(man.get("ngram_gguf")))


def gguf_missing(path, used):
    """B4: why a GGUF fetched in part by bench/gguf_fetch.py lacks bytes the engine reads, or None. Only files with a
    `<file>.ranges.json` manifest are checked (a full download has none): every tensor whose name passes `used` must
    lie inside the fetched ranges, else it would be read as zeros from the sparse file."""
    man = Path(str(path) + ".ranges.json")
    if not man.exists():
        return None
    try:
        rs = sorted((int(s), int(e)) for s, e in json.loads(man.read_text()))
    except (OSError, ValueError, TypeError) as e:
        return f"unreadable range list {man.name} ({e})"
    merged = []
    for s, e in rs:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    covered = lambda s, e: any(a <= s and e <= b for a, b in merged)  # noqa: E731
    try:
        from pockettitan import gguf_index
        tensors = gguf_index.read(path).tensors
    except Exception as e:  # noqa: BLE001  (header not fetched: zeros)
        return f"header not readable ({type(e).__name__}: {e})"
    miss = [t.name for t in tensors if used(t.name)
            and not covered(int(t.data_offset), int(t.data_offset) + int(t.n_bytes))]
    if miss:
        return f"{len(miss)} tensor(s) not downloaded, e.g. {miss[0]}"
    return None


def _check_gsq(p, cfg, engine):
    """A GSQ GGUF model (M-USE): config and tokenizer in the directory, every weight from the GGUF files of gsq.json, run
    by the exact Mac path (MacEngine with dense GGUF weights, skeleton load, experts in exact slots; bench/mac_run.py)."""
    problems = []
    try:
        from pockettitan.model_config import flatten_config
        cfg = flatten_config(cfg)
    except ValueError as e:
        problems.append(str(e))
    if engine != "mlx":
        problems.append("GSQ GGUF models run only on Apple Silicon (the MLX engine)")
    if cfg.get("model_type") != "qwen4_moe":
        problems.append(f"GSQ GGUF: model_type {cfg.get('model_type')!r} is not supported (only qwen4_moe)")
    try:
        files = gsq_files(p)
    except UserError as e:
        problems.append(str(e))
        files = {}
    for k, v in files.items():
        if v is not None and not v.is_file():
            problems.append(f"{GSQ_MANIFEST}: {k} {v} not found (see docs/MAC_QUICKSTART.md for the download)")
    if files and files.get("ngram_gguf") is None:
        problems.append(f"{GSQ_MANIFEST}: needs \"ngram_gguf\" (the n-gram Q8_0 GGUF; see docs/MAC_QUICKSTART.md)")
    # B4: a sparse download (bench/gguf_fetch.py) has the full size from the start; unfetched regions read as zeros
    nl = cfg.get("num_hidden_layers")
    used = {"gguf": lambda n: not (m := re.match(r"blk\.(\d+)\.", n)) or not isinstance(nl, int) or int(m[1]) < nl,
            "ngram_gguf": lambda n: n == "per_layer_token_embd.weight"}  # what the engine reads (layer nl+: MTP, unused)
    for k, v in files.items():
        if v is not None and v.is_file() and k in used:
            why = gguf_missing(v, used[k])
            if why:
                problems.append(f"{GSQ_MANIFEST}: {k} {v}: {why} (interrupted download? run the same "
                                "bench/gguf_fetch.py command again: it resumes)")
    if not any((p / f).exists() for f in ("tokenizer.json", "tokenizer_config.json")):
        problems.append("no tokenizer files")
    return dict(cfg=cfg, problems=problems, unpacked=None, path=p, id=p.resolve().name,
                gsq={k: str(v) for k, v in files.items()})


DENSE_TYPES = ("qwen3",)  # small dense models (the everyday agent's model, GOAL v6): held in memory by mlx_lm, Mac only


def _check_dense(p, cfg, engine, problems):
    """A dense MLX checkpoint (Qwen3-8B...): no expert file, nothing to pack; the whole model is loaded in memory."""
    if engine != "mlx":
        problems.append(f"model_type {cfg.get('model_type')!r} (dense) runs only on the Mac engine (MLX, held in memory)")
    if not isinstance(cfg.get("quantization"), dict):
        problems.append("not quantized: an MLX quantized checkpoint is required")
    miss = [k for k in ("num_hidden_layers", "num_key_value_heads", "head_dim") if not isinstance(cfg.get(k), int) or cfg[k] <= 0]
    if miss:
        problems.append(f"config.json: missing or invalid {', '.join(miss)}")
    names, gone = _tensor_names(p)
    if gone:
        problems.append(f"{len(gone)} checkpoint file(s) missing, e.g. {gone[0]} (incomplete download?)")
    if not names:
        problems.append("no safetensors weights found")
    if not any((p / f).exists() for f in ("tokenizer.json", "tokenizer_config.json")):
        problems.append("no tokenizer files")
    return dict(cfg=cfg, problems=problems, unpacked=None, path=p, id=p.resolve().name, dense=True)


def weights_gb(p):
    """Size of the checkpoint's safetensors files (= the memory the dense model takes)."""
    return sum(f.stat().st_size for f in Path(p).glob("*.safetensors")) / 1e9


def configure_dense(hw, m, o):
    """Dense model on the Mac: no expert cache and no skip rule; the context is the only choice. --max-ctx auto: the
    largest power of two whose 8-bit KV cache keeps weights + KV + overhead within the RAM available now (at least
    DEFAULT_CTX). -> (settings, plan-like dict, None, None). Too big for the machine (above MAC_DENSE_SHARE of the total)
    is refused; above what is available now is allowed with a warning (macOS moves other programs to swap)."""
    if o.vram_gb is not None or o.ram_gb is not None or o.skip_tau or o.sub_ranks or o.prefill_tau or o.runahead:
        raise UserError("a dense model is held whole in memory: --ram-gb, --vram-gb, --skip-tau, --sub-ranks, "
                        "--prefill-tau and --runahead do not apply")
    cfg, ram = m["cfg"], hw["ram"]
    top = min(MAX_CTX, cfg.get("max_position_embeddings") or MAX_CTX)
    w = weights_gb(m["path"])
    need = lambda c: w + kv_gb(cfg, c, "mlx") + ac.RAM_OVERHEAD_GB  # noqa: E731
    if o.max_ctx == AUTO_CTX:
        ctx = auto_ctx(cfg, o.budget_gb or ram["total_gb"], top, None, "mlx")
        while ctx > DEFAULT_CTX and need(ctx) > ram["avail_gb"]:
            ctx //= 2
    else:
        ctx = o.max_ctx
        if not MIN_CTX <= ctx <= top:
            raise UserError(f"--max-ctx must be between {MIN_CTX} and {top}")
    cap = o.budget_gb or MAC_DENSE_SHARE * ram["total_gb"]
    if need(ctx) > cap:
        why = (f"weights {w:.2f} GB + KV cache {kv_gb(cfg, ctx, 'mlx'):.2f} GB ({ctx} tokens) + overhead "
               f"{ac.RAM_OVERHEAD_GB} = {need(ctx):.2f} GB, more than {cap:.2f} GB")
        return None, dict(ok=False, reason=why, warnings=[]), None, why
    warn = []
    if need(ctx) > ram["avail_gb"]:
        warn.append(f"the dense model needs {need(ctx):.2f} GB and {ram['avail_gb']:.2f} GB are available now: "
                    "macOS will move other programs to swap (close some, or lower --max-ctx)")
    return (dict(engine="mlx-dense", max_ctx=ctx, weights_gb=round(w, 2), kv_gb=round(kv_gb(cfg, ctx, "mlx"), 2)),
            dict(ok=True, warnings=warn), None, None)


def _pack_state(p, cfg, engine):
    """Why the expert file is not usable (and what to do), or None."""
    why = _pack_problem(p, cfg, engine)
    if why is None or "pockettitan.planes" in why:
        return why
    return f"{why}: run `pockettitan pack --model {p}`"


def _pack_problem(p, cfg, engine):
    """One expert file for every system (experts_pc.bin): the PC and the Mac read the same bytes."""
    b, j = p / "experts_pc.bin", p / "experts_pc.json"
    if not b.exists() or not j.exists():
        return f"experts not packed yet ({b.name} missing or incomplete)"
    lay = _read_json(j)
    L, E, EB = lay.get("num_layers"), lay.get("num_experts"), lay.get("blob_bytes")
    fmt = lay.get("format")
    if fmt == "converting":
        back = " --back" if lay.get("to") == "pc-blob-v1" else ""
        return (f"{b.name} is in the middle of a format conversion: finish it with "
                f"`python -m pockettitan.planes {p}{back}` (or wait, if it is running)")
    if fmt not in ("pc-blob-v1", "pc-blob-v2"):
        return f"{j.name}: unknown format {fmt!r}"
    if (L, E) != (cfg["num_hidden_layers"], cfg["num_experts"]) or EB != blob_bytes(cfg):
        return f"{j.name} does not match config.json"
    if not isinstance(EB, int) or b.stat().st_size != L * E * EB:
        return f"{b.name} has the wrong size (interrupted pack?)"
    return None


# --------------------------------------------------------------------------------------------- configuration ----
# macOS counts free + inactive + speculative + purgeable as available and compresses memory under pressure: an 8 GB M2
# with 3.4-4.5 GB available ran a 1.5 GB cache with no swap growth (E68), which 1.5 GB of margin refused.
MAC_RAM_MARGIN_GB = 0.75
LIVE_CHARS = 6000  # prompt and answer text kept for the dashboard (the last characters)
# E68, 8 GB M2: resident + cache = 3.4 GB of MLX memory (43 %) ran steadily; at 3.9 GB macOS swapped and a run collapsed
# (1.57 tok/s). "Available" moves with what macOS compresses, so the cache is also capped by this share of the RAM.
MAC_DENSE_SHARE = 0.85  # a dense model plus its KV cache may take at most this share of the total memory
MAC_MAX_RAM_SHARE = 0.40  # of total_gb in decimal GB (8 GiB = 8.59 GB): about 2.5 GB of cache on 8 GiB
# E67/E68: the skip rule was measured with substitutes down to rank 32 (and, on the PC's Qwen3-Next, a lighter prompt at
# 0.15); the planner's skip threshold comes with them unless the user sets them.
DEFAULT_SUB_RANKS, DEFAULT_PREFILL_TAU = 32, 0.15
@dataclass
class Options:
    """User overrides; None = automatic."""
    vram_gb: float | None = None
    ram_gb: float | None = None
    budget_gb: float | None = None
    ram_budget_gb: float | None = None
    vram_budget_gb: float | None = None
    quality: str = "exact"  # default exact (user decision 2026-12-11): approximations only when asked
    skip_tau: float | None = None      # 0 = off
    runahead: int | None = None
    sub_ranks: int | None = None       # E60: resident substitutes for skipped experts down to this router rank; 0 = off
    prefill_tau: float | None = None   # E59: skip rule while reading the prompt; 0 = off
    cpu_experts: bool = True
    cpu_threads: int | None = None
    max_ctx: int = DEFAULT_CTX
    os_cache: bool = False


MLX_KV_BITS, MLX_KV_GROUP = 8, 64  # Mac: keys and values stored at 8 bits (E71: half the memory, PPL +0.05 %)


def kv_gb(cfg, ctx, engine=None):
    """Size of the KV cache of `ctx` positions: bf16 on the PC, 8 bits plus a 16-bit scale and bias per 64 on the Mac."""
    n = cfg["num_hidden_layers"]
    if cfg["model_type"] in ("qwen3_next", "qwen4_moe"):
        n //= cfg.get("full_attention_interval", 4)
    per = (MLX_KV_BITS + 32 / MLX_KV_GROUP) / 8 if engine == "mlx" else 2
    gb = n * 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * per * ctx / 1e9
    if engine == "mlx" and cfg["model_type"] == "qwen4_moe":  # mlx_qwen4.AttnCache[1]: the indexer's raw and block keys, bf16
        gb += n * 2 * cfg.get("indexer_kv_heads", 1) * cfg.get("indexer_head_dim", 128) * 2 * ctx / 1e9
    return gb


def auto_ctx(cfg, pool_gb, top, vram_gb=None, engine=None):
    """The context for --max-ctx auto (serve's default: agents send prompts of 10-30K tokens): the largest power of two
    whose KV cache takes <= AUTO_CTX_SHARE of the memory (RAM + VRAM, or --budget-gb), at least 4096.
    80B (KV on 12 of 48 layers) at 8 GB: 32K (0.8 GB); Qwen3-30B (all 48 layers) on an 8 GB Mac: 8K."""
    c = AUTO_CTX_MAX
    while c > 4096 and (c > top or kv_gb(cfg, c, engine) > AUTO_CTX_SHARE * pool_gb
                        or (vram_gb and kv_gb(cfg, c, engine) > AUTO_CTX_VRAM_SHARE * vram_gb)):
        c //= 2
    return min(c, top)


def model_info(m, engine):
    """autoconfig.model_info, corrected for a directory packed for MLX (its safetensors hold no experts)."""
    return ac.model_info(m["path"])


def check_budgets(o, mi, engine, vram, ram, extra):
    """The user's own cache sizes must respect the user's own budgets."""
    v, r = min(vram, mi["N_e_gb"]), min(ram, mi["N_e_gb"])  # larger caches than the model are not allocated
    vo, ro = ac.overheads(mi, "unified" if engine == "mlx" else "cuda")
    v += mi["resident_gb"] + vo + extra
    r += ro
    if engine == "mlx":
        v, r = 0.0, r + mi["resident_gb"] + extra
    for flag, cap, used in (("--budget-gb", o.budget_gb, v + r), ("--ram-budget-gb", o.ram_budget_gb, r),
                            ("--vram-budget-gb", o.vram_budget_gb, v)):
        if cap is not None and used > cap + 1e-6:
            raise UserError(f"the chosen cache sizes need {used:.1f} GB (RAM {r:.1f} + VRAM {v:.1f} in all, with the fixed "
                            f"parts), more than {flag} {cap:g}: lower --vram-gb / --ram-gb or leave them out")


def ctx_top(cfg, engine):
    """The longest context --max-ctx accepts. Qwen4 on the Mac: no cap since A2 (QSA indexer ported; 2600 tokens
    checked against the PC's exact reference, 16 of 16 greedy ids equal)."""
    return min(MAX_CTX, cfg.get("max_position_embeddings") or MAX_CTX)


def configure(hw, m, engine, o, disk_test=False):
    """configure_one; with --max-ctx auto, a smaller context when the chosen one leaves no room for the plan (an 8 GB
    Mac with the 30B: 8K needs 0.6 GB more than run's 2K)."""
    if m.get("dense"):
        return configure_dense(hw, m, o)
    if m.get("gsq"):
        return configure_gsq(hw, m, o)
    if o.max_ctx != AUTO_CTX:
        return configure_one(hw, m, engine, o, disk_test)
    cfg = m["cfg"]
    top = ctx_top(cfg, engine)
    pool = o.budget_gb or (hw["ram"]["total_gb"] + (0 if engine == "mlx" else (hw.get("gpu") or {}).get("total_gb") or 0))
    ctx = min(top, auto_ctx(cfg, pool, top, None if engine == "mlx" else (hw.get("gpu") or {}).get("total_gb"), engine))
    while True:
        r = configure_one(hw, m, engine, dataclasses.replace(o, max_ctx=ctx), disk_test)
        if r[0] is not None or ctx <= DEFAULT_CTX:
            return r
        ctx = max(DEFAULT_CTX, ctx // 2)


GSQ_SKELETON_GB = 1.9  # measured: resident 1.88 GB after load with --dense --skeleton (results/c2b_ab*.json)
GSQ_EXPERTS_GB = 12.1  # measured: routed experts of layers 0-39 in the IQ3_XXS GGUF
GSQ_FREE_GB = 6.5  # estimate: what the expert cache leaves to macOS, the apps, the KV cache and MLX on any Mac


def configure_gsq(hw, m, o):
    """GSQ GGUF settings: exact (no skip rule, no substitutes). Expert cache: 1.5 GB on an 8 GB Mac (the measured best of
    C2(b): 1.89 GB read 15 % less but swapped more), else total RAM - 6.5 GB (estimate), at most every expert."""
    for name in ("skip_tau", "sub_ranks", "prefill_tau"):
        if getattr(o, name):
            raise UserError(f"--{name.replace('_', '-')}: the GSQ path is exact (no skip rule)")
    if o.vram_gb is not None or o.runahead:
        raise UserError("on Apple Silicon there is no separate VRAM tier and no runahead: use --ram-gb")
    cfg, total = m["cfg"], hw["ram"]["total_gb"]
    top = ctx_top(cfg, "mlx")
    small = int(os.environ.get("PT_MAX_CTX") or 16384)  # R1-A: 32768 under test on < 12 GB (behind this flag)
    ctx = o.max_ctx if o.max_ctx != AUTO_CTX else min(top, small if total < 12 else 65536)
    if not MIN_CTX <= ctx <= top:
        raise UserError(f"--max-ctx must be between {MIN_CTX} and {top}")
    if o.ram_gb is not None:
        cache = o.ram_gb
    else:
        cache = 1.5 if total < 12 else min(GSQ_EXPERTS_GB, total - GSQ_FREE_GB)
    # B5: the unified-memory budget check of the other Mac paths (check_budgets): skeleton + KV cache + overhead + cache
    kv = kv_gb(cfg, ctx, "mlx")
    bmi = dict(resident_gb=GSQ_SKELETON_GB, N_e_gb=GSQ_EXPERTS_GB)
    fixed = GSQ_SKELETON_GB + kv + ac.overheads(bmi, "unified")[1]
    caps = [c for c in (o.budget_gb, o.ram_budget_gb) if c is not None]
    if o.ram_gb is None and caps and cache > min(caps) - fixed:  # automatic cache: fit it to the user's budget
        cache = math.floor((min(caps) - fixed) * 100) / 100
        if cache < ac.MIN_RAM_TIER_GB:
            why = (f"the GSQ model needs {fixed + ac.MIN_RAM_TIER_GB:.2f} GB (skeleton {GSQ_SKELETON_GB} + KV cache "
                   f"{kv:.2f} ({ctx} tokens) + overhead + the smallest expert cache {ac.MIN_RAM_TIER_GB}), more than "
                   f"the budget of {min(caps):g} GB")
            return None, dict(ok=False, reason=why, warnings=[]), None, why
    cache = round(max(0.5, cache), 2)
    check_budgets(o, bmi, "mlx", 0.0, cache, kv)
    st = dict(engine="mlx", cache_gb=cache, max_ctx=ctx, gsq=m["gsq"])
    pl = dict(ok=True, warnings=[], ram_gb=cache)
    mi = dict(resident_gb=GSQ_SKELETON_GB, kv_gb=round(kv, 2))
    return st, pl, mi, None


def configure_one(hw, m, engine, o, disk_test=False):
    """-> (settings for load() or None, planner's result, model info, why the planner found no room or None).
    Planner values are the default; each option that is set replaces one. Disk speed comes from autoconfig's cache unless disk_test."""
    cfg = m["cfg"]
    top = ctx_top(cfg, engine)
    if not MIN_CTX <= o.max_ctx <= top:
        raise UserError(f"--max-ctx must be between {MIN_CTX} and {top}")
    mi = model_info(m, engine)
    hw["disk"] = ac.get_disk(mi, not disk_test, 64.0, quiet=True)
    if engine == "mlx":
        hw = dict(hw, gpu=dict(hw["gpu"], kind="mps"))
    # the planner's overheads were measured with a 1024-token context: take the larger KV cache out of the budgets
    extra = round(max(0.0, kv_gb(cfg, o.max_ctx, engine) - kv_gb(cfg, 1024, engine)), 3)
    less = lambda b: None if b is None else b - extra  # noqa: E731
    onram = engine == "mlx"
    pl = ac.plan(hw, mi, ram_budget=less(o.ram_budget_gb) if onram else o.ram_budget_gb,
                 vram_budget=less(o.vram_budget_gb), pool_budget=less(o.budget_gb),
                 ram_margin=(MAC_RAM_MARGIN_GB if onram else 1.5) + (extra if onram else 0), vram_margin=0.5 + (0 if onram else extra),
                 quality=o.quality)
    if engine == "mlx":  # one memory (unified): the cache is the RAM tier; same strategies as the PC's CPU-expert mode
        if o.vram_gb is not None or o.runahead or not o.cpu_experts:
            raise UserError("on Apple Silicon there is no separate VRAM tier and no runahead: use --ram-gb")
        if not pl["ok"] and o.ram_gb is None:
            return None, pl, mi, pl["reason"]
        if o.ram_gb is not None:
            check_budgets(o, mi, engine, 0.0, o.ram_gb, extra)
        cache = pl["ram_gb"] if o.ram_gb is None else o.ram_gb
        if o.ram_gb is None:
            cap = MAC_MAX_RAM_SHARE * hw["ram"]["total_gb"] - mi["resident_gb"] - extra
            cache = max(ac.MIN_RAM_TIER_GB, math.floor(min(cache, cap) * 10) / 10)
        if o.skip_tau is not None:
            tau = o.skip_tau or None
        elif pl["ok"] and o.ram_gb is None:
            tau = pl["skip_tau"]
        else:
            tau = ac.choose_tau(min(1.0, cache / max(mi["N_e_gb"], 1e-9)), o.quality)[0]
        if (o.sub_ranks or o.prefill_tau) and not tau:
            raise UserError("--sub-ranks and --prefill-tau work with the skip rule: set --skip-tau too")
        sub = o.sub_ranks if o.sub_ranks is not None else (DEFAULT_SUB_RANKS if tau else 0)
        return dict(engine="mlx", cache_gb=cache, max_ctx=o.max_ctx, skip_tau=tau, sub_ranks=sub,
                    prefill_tau=o.prefill_tau or None), pl, mi, pl.get("reason")
    if not pl["ok"] and (o.vram_gb is None or o.ram_gb is None):
        return None, pl, mi, pl["reason"]
    vram = pl["vram_gb"] if o.vram_gb is None else o.vram_gb
    ram = pl["ram_gb"] if o.ram_gb is None else o.ram_gb
    if not o.cpu_experts and o.ram_gb is None and ac.SYS == "Windows":
        ram = min(ram, ac.PINNED_LIMIT_GB)
    if vram < mi["N_e_gb"] and ram < ac.MIN_RAM_TIER_GB:
        raise UserError(f"--ram-gb must be at least {ac.MIN_RAM_TIER_GB} (SSD reads land in the RAM tier)")
    if o.vram_gb is not None or o.ram_gb is not None:
        check_budgets(o, mi, engine, vram, ram, extra)
    if o.cpu_experts:
        if o.skip_tau is not None:
            tau = o.skip_tau or None
        elif pl["ok"] and o.vram_gb is None and o.ram_gb is None:
            tau = pl["skip_tau"]
        else:  # the quality rule depends on the cache size, which the user changed
            tau = ac.choose_tau(min(1.0, (vram + ram) / mi["N_e_gb"]), o.quality)[0]
        ra = o.runahead if o.runahead is not None else (pl["runahead"] if pl["ok"] else 0)
    else:
        if o.skip_tau or o.runahead or o.sub_ranks or o.prefill_tau:
            raise UserError("--skip-tau, --runahead, --sub-ranks and --prefill-tau need CPU experts (remove --no-cpu-experts)")
        tau, ra = None, 0
    if (o.sub_ranks or o.prefill_tau) and not tau:
        raise UserError("--sub-ranks and --prefill-tau work with the skip rule: set --skip-tau too")
    threads = o.cpu_threads or min(12, hw["cpu"]["physical"] or 1)
    sub = o.sub_ranks if o.sub_ranks is not None else (DEFAULT_SUB_RANKS if tau else 0)
    # Qwen3-Next reads the prompt layer by layer, exact (E74: 2,876 tokens in 78 s at 8 GB, against 331 s with the light
    # token-by-token rule); the light rule (E59) stays available with --prefill-tau
    ptau = o.prefill_tau if o.prefill_tau is not None else None
    return dict(engine="fast", vram_gb=vram, ram_gb=ram, skip_tau=tau, runahead=ra, cpu_experts=o.cpu_experts,
                cpu_threads=threads, max_ctx=o.max_ctx, direct=not o.os_cache, sub_ranks=sub,
                prefill_tau=ptau or None), pl, mi, pl.get("reason")


# --------------------------------------------------------------------------------------------------- loading ----
def _layout(c):
    """B6: a cache's structure: class, quantization and nested caches (mlx_qwen4.AttnCache holds two)."""
    kids = getattr(c, "caches", None)
    return (type(c).__name__, getattr(c, "bits", None), getattr(c, "group_size", None),
            None if kids is None else tuple(_layout(k) for k in kids))


def _offsets(c):
    """B6: the positions of a cache's trimmable parts (attention keys and values, the QSA indexer's keys)."""
    kids = getattr(c, "caches", None)
    if kids is not None:
        return [o for k in kids for o in _offsets(k)]
    return [c.offset] if c.is_trimmable() else []


class MLXEngine:
    """pockettitan.fast_mlx.MacEngine (Apple Silicon) behind the methods Session uses: same expert file, cache policy,
    skip rule and substitutes as the PC engine (pockettitan/core)."""
    prefill_chunk = 4096  # A1: Session feeds the prompt in calls this long; StreamMoE takes T > 1 layer by layer (E84)

    def __init__(self, path, cache_gb, skip_tau=None, sub_ranks=0, prefill_tau=None, profile=None, gsq=None, tokenizer=None, **_):
        from pockettitan.fast_mlx import MacEngine
        kw = {}
        if gsq:  # M-USE: the exact GSQ path, the settings of bench/mac_run.py --dense --skeleton --exact_slots
            kw = dict(gguf=gsq["gguf"], ngram_gguf=gsq["ngram_gguf"], dense_gguf=True, skeleton=True, exact_slots=True)
        self.e = MacEngine(path, cache_gb=cache_gb, skip_tau=skip_tau, sub_ranks=sub_ranks, prefill_tau=prefill_tau,
                           profile=profile, tokenizer=tokenizer, log=lambda m: ENGINE_LOG and print(m, file=sys.stderr), **kw)
        self.prefix_checkpoint = bool(os.environ.get("PT_PREFIX_CHECKPOINT") == "1" and gsq
                                      and not (skip_tau or sub_ranks or prefill_tau)
                                      and self.e.model_type == "qwen4_moe")
        self.system_block = bool(os.environ.get("PT_SYSTEM_BLOCK") == "1" and gsq
                                 and not (skip_tau or sub_ranks or prefill_tau)
                                 and self.e.model_type == "qwen4_moe")
        try:
            from pockettitan.long_prompt import eligible
            self.auto_long = not (skip_tau or sub_ranks or prefill_tau) and eligible(self.e, gsq)
            self._long_verified = None
            self.reset()
        except BaseException:
            self.e.close(save_profile=False)
            raise

    def reset(self):
        self.cache = self.e.new_cache(MLX_KV_BITS, MLX_KV_GROUP)

    def reset_all(self):
        self.e.reset_all()
        self.reset()

    def prefill(self, ids):
        if PT_CLEAR_CHUNK:  # M-RAM6 2: the allocator's cached buffers go back to the OS between prompt chunks
            import mlx.core as mx
            mx.clear_cache()
        return self.e.forward(list(ids), self.cache, decoding=False)

    def long_prefill(self, ids):
        if self._long_verified is None:
            from pockettitan.long_prompt import check_kernels
            try:
                self._long_verified = check_kernels(self.e.src)
            except (RuntimeError, ValueError, OSError):
                self._long_verified = False
        if not self._long_verified or len(ids) < 512:
            return self.prefill(ids)
        eng = self.e
        old = eng.prompt_budget, eng.prompt_trim, eng.auto_packed
        try:
            eng.prompt_budget, eng.prompt_trim, eng.auto_packed = 750_000_000, True, True
            return self.prefill(ids)
        finally:
            eng.prompt_budget, eng.prompt_trim, eng.auto_packed = old

    def step(self, tok):
        return self.e.forward([int(tok)], self.cache, decoding=True)

    def logits(self, h):
        import mlx.core as mx
        return h.astype(mx.float32)

    def update_cache(self):
        self.e.end_token()

    def rewind(self, n):
        from mlx_lm.models.cache import trim_prompt_cache
        trim_prompt_cache(self.cache, self.cache[0].offset - n)

    def _pos(self):
        return next(c.offset for c in self.cache if c.is_trimmable())

    def snapshot(self):
        """Qwen3-Next: the recurrent layers' state (MLX arrays are immutable: keeping the references is a copy) and the
        position; the attention layers are cut back to it on restore."""
        return dict(pos=self._pos(), st=[None if c.is_trimmable() else list(c.cache) for c in self.cache])

    def restore(self, snap):
        for c, st in zip(self.cache, snap["st"]):
            if st is None:
                c.trim(c.offset - snap["pos"])
            else:
                c.cache = list(st)

    def park(self):
        """Hand over the current cache (kept aside by Session) and start an empty one."""
        c, self.cache = self.cache, None
        self.reset()
        return c

    def unpark(self, c):
        self.cache = c

    @staticmethod
    def cache_bytes(c, snaps=()):
        """Bytes of a cache and of checkpoints taken on it (arrays shared between them are counted once)."""
        from mlx.utils import tree_flatten
        arrs = [v for x in c for _, v in tree_flatten(x.state)] + [v for sn in snaps for _, v in tree_flatten(sn["st"])]
        return sum({id(v): v.nbytes for v in arrs if hasattr(v, "nbytes")}.values())

    prefix_ext = ".safetensors"

    def prefix_bytes(self, n):
        from mlx.utils import tree_flatten  # 8-bit caches hold (data, scales, biases) tuples, and plain numbers
        return sum(v.nbytes for c in self.cache for _, v in tree_flatten(c.state) if hasattr(v, "nbytes"))

    def save_prefix(self, f, n):
        from mlx_lm.models.cache import save_prompt_cache
        assert self._pos() == n, "the engine must hold exactly the saved tokens"
        save_prompt_cache(str(f), self.cache)  # safetensors; the name need not end in .safetensors

    def load_prefix(self, f, n):
        from mlx_lm.models.cache import load_prompt_cache
        cache = load_prompt_cache(str(f))
        # B6: the same structure as a fresh cache (nested classes, quantization) and every position at n
        if len(cache) != len(self.cache) or any(_layout(a) != _layout(b) for a, b in zip(cache, self.cache)):
            return False
        if any(o != n for c in cache for o in _offsets(c)):
            return False
        self.cache = cache
        return self._pos() == n

    def close(self):
        self.e.close()


class DenseMLXEngine(MLXEngine):
    """A dense model (Qwen3-8B...) loaded whole by mlx_lm, behind the same methods: no expert file, no streaming."""

    def __init__(self, path=None, model=None, **_):
        if model is None:
            from mlx_lm import load as mlx_load
            model = mlx_load(str(path))[0]
        self.model = model
        self.stats = dict(tokens=0, prompt_tokens=0)
        self.phase = "idle"
        self.reset()

    def reset(self):
        from mlx_lm.models.cache import KVCache, QuantizedKVCache, make_prompt_cache
        self.cache = [QuantizedKVCache(group_size=MLX_KV_GROUP, bits=MLX_KV_BITS) if type(c) is KVCache else c
                      for c in make_prompt_cache(self.model)]

    def reset_all(self):
        self.reset()

    def _forward(self, ids, phase):
        import mlx.core as mx
        self.phase = phase
        out = self.model(mx.array([ids]), cache=self.cache)[0, -1]
        mx.eval(out)
        return out

    def prefill(self, ids):
        return self._forward(list(ids), "prefill")

    def step(self, tok):
        return self._forward([int(tok)], "decode")

    def update_cache(self):
        self.stats["tokens"] += 1
        if self.phase == "prefill":
            self.stats["prompt_tokens"] += 1

    def close(self):
        pass


# B6: environment switches that change the engine's math (experiments; unset = default), part of a saved prompt's key
MATH_ENV = ("PT_FP32_STREAM", "PT_FUSE_GU", "PT_ATTN_SCORE_MB", "PT_IDX_ROWS", "PT_MASK_SLICED",
            "POCKETTITAN_MLX_BATCH", "POCKETTITAN_COMPILE")


def store_identity(m, settings, *, packed_prefill=None):
    """B6: what a saved prompt state depends on beyond the model's name and the engine settings: the weight files
    (path, size, modification time: replaced weights at the same path never match), the KV cache format and the math
    switches. The chat template and think level need nothing here: they change the token ids, which are in the key."""
    p = Path(m["path"])
    files = sorted(p.glob("*.safetensors")) + [p / "experts_pc.bin", p / "config.json", p / GSQ_MANIFEST]
    files += [Path(v) for v in (settings.get("gsq") or {}).values() if v]
    ident = []
    for f in files:
        try:
            st = f.stat()
        except OSError:
            continue
        ident.append([str(f.resolve()), st.st_size, st.st_mtime_ns])
    switches = [[k, os.environ.get(k)] for k in MATH_ENV]
    # Isolate experimental Metal prompt states without invalidating existing
    # default caches when the new path is disabled.
    if packed_prefill is None:
        mode = os.environ.get("PT_PACKED_PREFILL")
        packed_prefill = int(mode) if mode in ("1", "2") else 0
    if packed_prefill:
        switches.append(["PT_PACKED_PREFILL", str(int(packed_prefill))])
    return [ident, [MLX_KV_BITS, MLX_KV_GROUP], switches]


def load(m, settings):
    """Load tokenizer and engine -> Session. Engine messages go to stderr (stdout carries only generated text)."""
    s = dict(settings)
    kind, max_ctx = s.pop("engine"), s["max_ctx"]
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from pockettitan.tokenizer import load_tokenizer
            tok = load_tokenizer(m["path"])  # tokenizers + transformers' template renderer: ~60 MB less RAM
            if not getattr(tok, "chat_template", None):
                raise UserError("the model has no chat template")
            from pockettitan.core.warmstart import profile_path
            if kind != "mlx-dense":
                s["profile"] = profile_path(m["path"])  # the user's most used experts, preloaded; updated at close
            if kind == "mlx-dense":
                eng = DenseMLXEngine(m["path"])
            elif kind == "mlx":
                s.pop("max_ctx", None)
                eng = MLXEngine(m["path"], tokenizer=tok, **s)
            else:
                import torch
                if not torch.cuda.is_available():
                    raise UserError("torch cannot use the GPU (torch.cuda.is_available() is False): check the driver")
                from pockettitan.fast_next import make_engine
                ptau = s.pop("prefill_tau", None)
                eng = make_engine(str(m["path"]), **s)
                if ptau:
                    if not hasattr(eng, "prefill_tau"):
                        raise UserError("--prefill-tau: this model's engine reads the prompt in batches (no per-token skip rule)")
                    eng.prefill_tau = ptau
    except UserError:
        raise
    except ImportError as e:
        raise UserError(f"missing package: {e} (run `pockettitan doctor`)") from e
    except Exception as e:  # noqa: BLE001  (disk, CUDA out of memory, C compiler, ...)
        raise UserError(f"could not load the model: {brief(e)}") from e
    try:
        return _make_session(m, settings, eng, tok, kind, max_ctx)
    except BaseException:
        if kind == "mlx":
            eng.e.close(save_profile=False)
        raise


def _make_session(m, settings, eng, tok, kind, max_ctx):
    gen = {}
    if (m["path"] / "generation_config.json").exists():
        gen = _read_json(m["path"] / "generation_config.json")
    # Qwen3-Next: token by token, small chunks keep cancellation and progress responsive; with layer-major reading (E74)
    # the chunk is the engine's prefill_chunk (one pass over the expert file per chunk)
    rewind = None
    if m["cfg"]["model_type"] in ("qwen3_moe",) + DENSE_TYPES:  # plain attention: forgetting the last tokens = moving the position
        def rewind_pc(n):
            eng.pos = n
            eng.route_log.clear()
        rewind = eng.rewind if kind in ("mlx", "mlx-dense") else rewind_pc
    # saved first messages match only this model with the settings that shape its state (not the memory sizes)
    tag = json.dumps([m["id"], kind, sorted((k, str(v)) for k, v in settings.items()
                                            if not any(w in k for w in ("gb", "ctx", "profile", "thread")))]
                     + store_identity(m, settings, packed_prefill=eng.e.packed_prefill if kind == "mlx" else False))
    home = Path(os.environ.get("POCKETTITAN_HOME") or Path.home() / ".pockettitan")
    prompt_dir = home / "prompts" / Path(m["path"]).name
    if getattr(eng, "system_block", False):
        tag += f":system-block-v1:{eng.prefill_chunk}"
        prompt_dir = prompt_dir / "system-block-v1"
    store = None if os.environ.get("POCKETTITAN_PROMPT_STORE") == "0" else promptstore.PromptStore(prompt_dir, tag)
    return Session(eng, tok, max_ctx, eos_ids(gen, m["cfg"], tok), default_sampling(gen),
                   chunk=(getattr(eng, "prefill_chunk", 0) or 4) if m["cfg"]["model_type"] in ("qwen3_next", "qwen4_moe") else 512,
                   model_id=m["id"], rewind=rewind,
                   store=store)


def eos_ids(gen, cfg, tok):
    out = set()
    for v in (gen.get("eos_token_id"), cfg.get("eos_token_id"), getattr(tok, "eos_token_id", None)):
        out |= set(v) if isinstance(v, (list, tuple)) else ({v} if isinstance(v, int) else set())
    return out


# ------------------------------------------------------------------------------------------------- sampling ----
@dataclass
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0          # 0 = off
    seed: int | None = None


def default_sampling(gen):
    """The model's generation_config.json; greedy without one."""
    if not gen.get("do_sample"):
        return Sampling()
    return Sampling(float(gen.get("temperature", 1.0)), float(gen.get("top_p", 1.0)), int(gen.get("top_k") or 0))


TOP_ON_DEVICE = 4096  # with top_k off, the device hands over the best 4096 (and the total mass): enough unless top_p is near 1


def _sample_top(logits, s, rng):
    """sample() for a torch tensor: top-k on the device, only k values (not 150-250k logits) go to the host.
    Same distribution as the host path; draws can differ only on exactly tied logits. None: fall back."""
    import numpy as np
    import torch
    n = logits.numel()
    if not 0 < s.top_k < n and s.top_p >= 1:
        return None  # the whole vector is needed anyway
    x = logits.detach().reshape(-1).double()
    k = s.top_k if 0 < s.top_k < n else min(TOP_ON_DEVICE, n)
    v, i = torch.topk(x, k)  # sorted, largest first
    tot = torch.exp((x - v[0]) / s.temperature).sum().view(1) if not 0 < s.top_k < n else v[:1]
    h = torch.cat([v, i.double(), tot]).cpu().numpy()
    v, idx, tot = h[:k], h[k:2 * k].astype(np.int64), h[2 * k]
    p = np.exp(v / s.temperature - v[0] / s.temperature)
    if not np.isfinite(p).all() or not np.isfinite(tot):
        raise RuntimeError("the model produced non-finite logits")
    c = np.cumsum(p / (p.sum() if 0 < s.top_k < n else tot))
    if not 0 < s.top_k < n and c[-1] < s.top_p and k < n:
        return None  # the best TOP_ON_DEVICE do not reach top_p: the host path takes the whole vector
    m = min(len(c), int(np.searchsorted(c, s.top_p)) + 1)  # smallest set with probability >= top_p
    return int(idx[min(m - 1, int(np.searchsorted(c[:m], rng.random() * c[m - 1], side="right")))])


def sample(logits, s, rng):
    if s.temperature < 1e-5:
        return int(logits.argmax())
    import numpy as np
    if hasattr(logits, "detach"):  # torch
        t = _sample_top(logits, s, rng)
        if t is not None:
            return t
        logits = logits.detach().cpu().numpy()
    a = np.asarray(logits, dtype=np.float64)
    idx = np.argpartition(a, -s.top_k)[-s.top_k:] if 0 < s.top_k < a.size else np.arange(a.size)
    idx = idx[np.argsort(-a[idx], kind="stable")]
    v = a[idx] / s.temperature
    p = np.exp(v - v[0])
    if not np.isfinite(p).all():
        raise RuntimeError("the model produced non-finite logits")
    c = np.cumsum(p / p.sum())
    n = min(len(c), int(np.searchsorted(c, s.top_p)) + 1)  # smallest set with probability >= top_p
    return int(idx[min(n - 1, int(np.searchsorted(c[:n], rng.random() * c[n - 1], side="right")))])


# ------------------------------------------------------------------------------------------------ streaming ----
class TextStream:
    """Tokens -> text pieces: never splits a multi-byte character, and withholds text that may begin a stop string."""

    def __init__(self, tok, stop=()):
        self.tok, self.stop = tok, [s for s in stop if s]
        self.ids, self.a, self.b, self.held, self.stopped = [], 0, 0, "", False

    def _dec(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def push(self, t):
        self.ids.append(t)
        old, new = self._dec(self.ids[self.a:self.b]), self._dec(self.ids[self.a:])
        if len(new) <= len(old) or new.endswith("�"):
            return ""
        self.a, self.b = self.b, len(self.ids)
        return self._emit(new[len(old):])

    def _emit(self, piece):
        s = self.held + piece
        cut = [i for i in (s.find(x) for x in self.stop) if i >= 0]
        if cut:
            self.stopped, self.held = True, ""
            return s[:min(cut)]
        keep = max((n for x in self.stop for n in range(1, len(x)) if s.endswith(x[:n])), default=0)
        self.held = s[len(s) - keep:]
        return s[:len(s) - keep]

    def finish(self):
        if self.stopped:
            return ""
        old, new = self._dec(self.ids[self.a:self.b]), self._dec(self.ids[self.a:])
        out = self._emit(new[len(old):])
        if not self.stopped:
            out, self.held = out + self.held, ""
        return out


# ------------------------------------------------------------------------------------------------ thinking ----
# Reasoning ("thinking") models write their reasoning between <think> and </think>, then the answer. The user picks a
# level; each level maps to the chat-template arguments of the model's family (the first the template accepts):
# Qwen4: reasoning_effort xhigh / high / low / off; Qwen3.8: xhigh / medium / low, enable_thinking false; Qwen3: the
# enable_thinking switch. Strata maps levels the same way (serve/qwen4_dialect.py); DwarfStar has --think-level 0-100.
THINK_LEVELS = ("model", "off", "low", "high", "max")
THINK_KWARGS = {
    "model": [{}],
    "off": [{"enable_thinking": False}, {"reasoning_effort": "off"}],
    "low": [{"reasoning_effort": "low"}, {}],
    "high": [{"reasoning_effort": "high"}, {"reasoning_effort": "medium"}, {}],
    "max": [{"reasoning_effort": "xhigh"}, {"reasoning_effort": "max"}, {"reasoning_effort": "high"}, {}],
}
# When a thinking budget runs out, the thinking is closed the way the model would close it and the model answers:
# the technique of Qwen's thinking-budget recipe and Strata's reasoning_budget_tokens (a short wrap-up, then </think>).
WRAP_UP = "\n\nI have thought about this long enough; time to give my answer."  # + the template's own closing
# Qwen's recommended sampling without thinking (Strata uses it too; its presence penalty 1.5 is not implemented here)
NO_THINK_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20)
ANSWER_ROOM_MIN, ANSWER_RESERVE_MIN = 1024, 512  # Strata's answer-room rule: with max_tokens >= 1024, keep 1/4 for the answer


@dataclass
class Think:
    """What the user asked for: a level, and at most this many tokens / seconds of thinking (None = no limit)."""
    level: str = "model"
    budget: int | None = None
    seconds: float | None = None


@dataclass
class Result:
    finish_reason: str = "length"   # stop | length | cancelled
    prompt_tokens: int = 0
    reused_tokens: int = 0          # prompt tokens already in the engine's state (previous turn)
    completion_tokens: int = 0
    ttft_s: float = 0.0
    decode_s: float = 0.0
    reasoning_tokens: int = 0       # tokens of thinking (included in completion_tokens)
    reasoning_s: float | None = None  # seconds from the first generated token to the end of the thinking
    think_cut: str | None = None    # "tokens" or "time" when a thinking budget closed the thinking
    ids: list = field(default_factory=list, repr=False)  # tokens after the prompt (generated, plus any wrap-up)

    prior_model_s: float = 0.0  # completed generations before the final tool-assisted answer

    @property
    def tok_s(self):
        return (self.completion_tokens - 1) / self.decode_s if self.decode_s > 0 and self.completion_tokens > 1 else 0.0


class Session:
    """One engine + tokenizer. Not thread-safe: one generation at a time, always from the thread that loaded it."""

    def __init__(self, eng, tok, max_ctx, eos, defaults=None, chunk=512, model_id="model", rewind=None, store=None):
        self.eng, self.tok, self.max_ctx, self.eos = eng, tok, max_ctx, set(eos)
        self.store = store if hasattr(eng, "save_prefix") else None  # long first messages kept on disk (promptstore.py)
        self.defaults, self.chunk, self.model_id = defaults or Sampling(), chunk, model_id
        self.rewind = rewind  # rewind(n): keep only the first n tokens of the engine's state; None = impossible
        self._sep = {}  # think level -> tokens between an answer and the next turn (None: impossible); see next_turn
        self.fed, self.dirty = [], False  # tokens in the engine's state; engine call in progress or failed
        # engines with recurrent layers (no rewind): copies of their state at the end of recent prompts
        self.ckpts = []  # dict(pos, ids: tuple of the tokens before pos, snap)
        self.prefix_checkpoint = not rewind and getattr(eng, "prefix_checkpoint", False)
        self.parked = []  # M-PFX: other conversations, most recently used last: dict(cache, fed, ckpts, bytes)
        self.slots = PFX_SLOTS if hasattr(eng, "park") else 1
        self._kw = {}  # think level -> chat-template arguments
        self.turn_id = self._single("<|im_start|>")  # where a turn starts (Qwen chat format)
        self.system_markers = None
        if self.store and not rewind and getattr(eng, "system_block", False):
            self.system_markers = tuple(self.tok.encode(x, add_special_tokens=False) for x in
                                        ("<|im_start|>system\n", "<|im_end|>\n", "<|im_start|>user\n"))
        ids = [self._single(t) for t in ("<think>", "</think>")]
        self.think_ids = tuple(ids) if None not in ids else None
        self.wrap_ids = self.short_ids = None
        if self.think_ids:
            close = self._closing()
            self.wrap_ids = self.tok.encode(WRAP_UP + close, add_special_tokens=False)
            self.short_ids = self.tok.encode(close.rstrip() or "</think>", add_special_tokens=False)
            if self.think_ids[1] not in self.wrap_ids or self.think_ids[1] not in self.short_ids:
                self.think_ids = self.wrap_ids = self.short_ids = None

    def _closing(self):
        """How the chat template closes a thinking block before the answer: Qwen3/3.8 write "\n</think>\n\n", Qwen4
        "</think>". Read from the template itself; Qwen3's form when the template does not say."""
        try:
            text = self.tok.apply_chat_template(
                [dict(role="user", content="q"), dict(role="assistant", content="CQXQC", reasoning_content="RQXQR")],
                tokenize=False)
            i, j = text.index("RQXQR") + 5, text.index("CQXQC")
            if i <= j and "</think>" in text[i:j]:
                return text[i:j]
        except Exception:  # noqa: BLE001  (templates without reasoning_content, fake tokenizers)
            pass
        return "\n</think>\n\n"

    def _single(self, text):
        """The id of a token spelled exactly `text`, or None."""
        try:
            ids = self.tok.encode(text, add_special_tokens=False)
        except Exception:  # noqa: BLE001  (fake tokenizers in tests)
            return None
        return ids[0] if isinstance(ids, list) and len(ids) == 1 else None

    def think_kwargs(self, level):
        """Chat-template arguments for a think level: the first candidate the template renders without an error."""
        if level not in THINK_LEVELS:
            raise UserError(f"unknown think level {level!r}: use {', '.join(THINK_LEVELS)}")
        if level not in self._kw:
            probe = [dict(role="user", content="hi")]
            for kw in THINK_KWARGS[level]:
                try:
                    self.tok.apply_chat_template(probe, add_generation_prompt=True, **kw)
                    self._kw[level] = kw
                    break
                except Exception:  # noqa: BLE001  (the template raises for levels it does not know)
                    continue
            else:
                self._kw[level] = {}
        return self._kw[level]

    def thinks(self, ids):
        """Does this prompt end inside <think> (the model starts by thinking)?"""
        if not self.think_ids:
            return False
        tail = ids[-4:]
        return self.think_ids[0] in tail and self.think_ids[1] not in tail[tail.index(self.think_ids[0]):]

    def encode(self, messages, think="model", gen=True, tools=None):
        try:
            kw = dict(self.think_kwargs(think), **({"tools": tools} if tools else {}))
            ids = self.tok.apply_chat_template(messages, add_generation_prompt=gen, **kw)
        except Exception as e:  # noqa: BLE001  (jinja raises many types)
            raise UserError(f"the chat template rejected the messages: {e}") from e
        if not isinstance(ids, list):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(i) for i in ids]

    def next_turn(self, history, content, think="model"):
        """Prompt ids for a new user message after `history` (prompt + generated ids of the last turn), without
        re-encoding the answer: text -> tokens need not give back the generated tokens (and a template may drop
        earlier thinking), and then nothing could be reused. The model keeps what it generated, its thinking
        included. None if the chat template does not simply append turns."""
        if think not in self._sep:
            # probe: [user a, assistant b] must be a prefix of [user a, assistant b, user c], and b must end with an
            # end-of-turn token; what follows that token (a newline) is the separator. A system header written by
            # the template (Qwen3.8's reasoning effort) is the same in both, so it does not matter.
            ab = [dict(role="user", content="a"), dict(role="assistant", content="b")]
            base = self.encode(ab, think, gen=False)
            full = self.encode(ab + [dict(role="user", content="c")], think)
            i = max((i for i, t in enumerate(base) if t in self.eos), default=None)
            ok = i is not None and full[:len(base)] == base
            self._sep[think] = (base[i:], ab) if ok else None
            if not ok:  # templates that render a finished last turn differently (Qwen3: an empty <think> block):
                # the user turn alone must then be the tail of the conversation
                a = self.encode([dict(role="user", content="a")], think)
                c = self.encode([dict(role="user", content="c")], think)
                mid = full[len(a):len(full) - len(c)]
                i = next((i for i, t in enumerate(mid) if t in self.eos), None)
                if i and full[:len(a)] == a and full[len(full) - len(c):] == c:  # i > 0: the answer comes first
                    self._sep[think] = (mid[i:], None)
        if self._sep[think] is None:
            return None
        sep, ab = self._sep[think]
        if ab is None:
            return history + sep + self.encode([dict(role="user", content=content)], think)
        base = self.encode(ab, think, gen=False)
        full = self.encode(ab + [dict(role="user", content=content)], think)
        if full[:len(base)] != base:
            return None
        return history + sep + full[len(base):]

    def room(self, n_prompt, max_tokens=None):
        """Tokens that may be generated: max_tokens, cut to what is left of the context (agents ask for 32K and more:
        the answer then ends with finish "length" where the context ends). ContextOverflow if the prompt does not fit."""
        if max_tokens is not None and max_tokens < 1:
            raise UserError(f"max_tokens must be a positive integer (got {max_tokens!r})")  # B8: 0 meant "no limit"
        left = self.max_ctx - n_prompt
        if left < 1:
            raise ContextOverflow(f"prompt ({n_prompt} tokens) does not fit the context of {self.max_ctx} tokens "
                                  "(--max-ctx)")
        return min(max_tokens or left, left)

    def _call(self, fn, *a):
        self.dirty = True       # stays set if the engine raises: its state is then unknown
        r = fn(*a)
        self.dirty = False
        return r

    def _pick(self, h, s, rng):
        return sample(self.eng.logits(h), s, rng)

    def _prompt_cut(self, ids):
        # Start of the generation prompt (the last <|im_start|>), else before the last token.
        if self.turn_id is None:
            return len(ids) - 1
        return next((i for i in range(len(ids) - 1, max(-1, len(ids) - 16), -1)
                     if ids[i] == self.turn_id), len(ids) - 1)

    def _matching_snapshot(self, ckpts, ids, n):
        best = None
        for c in ckpts:
            pos = c["pos"]
            if pos > n or (best and pos <= best["pos"]) or tuple(ids[:pos]) != c["ids"]:
                continue
            if "chunk" in c:
                # A5 stores only a run of whole chunks starting at 0. A new split anywhere
                # before that position could change the math, even with identical token IDs.
                boundary = promptstore.boundary(ids, self.turn_id) if self.store else None
                if (not self.prefix_checkpoint or c["chunk"] != self.chunk or self._prompt_cut(ids) < pos
                        or (boundary is not None and boundary < pos)):
                    continue
            best = c
        return best

    def _usable(self, fed, ckpts, ids):
        """Prompt tokens a state (fed, ckpts) can serve without reading them again (the rules of _stream)."""
        top = min(len(fed), len(ids) - 1)
        n = next((i for i in range(top) if fed[i] != ids[i]), top)
        if n == len(fed) or (self.rewind and n):
            return n
        ck = self._matching_snapshot(ckpts, ids, n)
        return ck["pos"] if ck else 0

    def _switch(self, ids):
        """M-PFX: serve this prompt from the kept conversation that already holds most of it; keep the current one
        aside when the prompt would otherwise throw it away."""
        cur = self._usable(self.fed, self.ckpts, ids)
        best = max(self.parked, key=lambda p: self._usable(p["fed"], p["ckpts"], ids), default=None)
        bn = self._usable(best["fed"], best["ckpts"], ids) if best else 0
        lost = len(self.fed) - cur  # tokens of the current state this prompt would throw away
        if bn <= cur and lost < PFX_PARK_MIN:
            return
        nb = None
        if bn <= cur and cur >= PFX_PARK_MIN:
            # B7: the prompt reuses a part of the state but would throw away more than it reuses (a side request on a
            # long conversation): keep the state aside, if it fits the byte cap, and read the shared part again
            if lost <= cur:
                return
            nb = self.eng.cache_bytes(self.eng.cache, [k["snap"] for k in self.ckpts])
            # only if it stays parked: the loop below drops the shortest states first (the slots, the byte cap); a state
            # parked and dropped at once would lose the shared part too
            longer = [p for p in self.parked if len(p["fed"]) > len(self.fed)]
            if len(longer) + 1 > self.slots - 1 or sum(p["bytes"] for p in longer) + nb > PFX_PARK_GB * 1e9:
                return
        if len(self.fed) >= PFX_PARK_MIN:
            if nb is None:
                nb = self.eng.cache_bytes(self.eng.cache, [k["snap"] for k in self.ckpts])  # before the swap (may raise)
            c = self._call(self.eng.park)
            self.parked.append(dict(cache=c, fed=self.fed, ckpts=self.ckpts, bytes=nb))
        else:
            self._call(self.eng.reset)
        self.fed, self.ckpts = [], []
        if best is not None and bn > cur:
            self.parked.remove(best)
            self._call(self.eng.unpark, best["cache"])
            self.fed, self.ckpts = best["fed"], best["ckpts"]
        while self.parked and (len(self.parked) > self.slots - 1
                               or sum(p["bytes"] for p in self.parked) > PFX_PARK_GB * 1e9):
            # the shortest goes first (the cheapest to read again): an agent's main conversation outlives its side requests
            self.parked.remove(min(self.parked, key=lambda p: len(p["fed"])))

    def stream(self, ids, *args, **kw):
        """_stream, with the prompt and the text so far kept on the engine for the dashboard (`live_text`, local only;
        POCKETTITAN_LIVE_TEXT=0 turns it off)."""
        tgt = getattr(self.eng, "e", self.eng)  # the Mac wrapper: telemetry watches the MacEngine inside
        if os.environ.get("POCKETTITAN_LIVE_TEXT", "1") == "0":
            yield from self._stream(ids, *args, **kw)
            return
        lt = dict(prompt=self.tok.decode(ids[-LIVE_CHARS:])[-LIVE_CHARS:], prompt_tokens=len(ids), read=0,
                  thinking="", answer="", done=False)
        tgt.live_text = lt
        inner = self._stream(ids, *args, **kw)
        try:
            for ev in inner:
                k, v = ev
                if k == "prefill":
                    lt["read"] = v[0]
                elif k == "reasoning":
                    lt["thinking"] = (lt["thinking"] + v)[-LIVE_CHARS:]
                elif k == "text":
                    lt["answer"] = (lt["answer"] + v)[-LIVE_CHARS:]
                elif k == "done":
                    lt["done"] = True
                yield ev
        finally:
            inner.close()
            lt["done"] = True

    def _stream(self, ids, max_tokens=None, sampling=None, stop=(), cancel=lambda: False, think=None):
        """Generator of ("prefill", (done, total)), ("reasoning", str) and ("text", str), then one ("done", Result).
        `cancel()` is polled between tokens. Closing the generator early is safe. `think` (a Think) limits the
        thinking; the thinking is recognised from the prompt (it ends inside <think>) or from a first <think> token."""
        if not ids:
            raise UserError("empty prompt")
        explicit = max_tokens
        max_tokens, s = self.room(len(ids), max_tokens), sampling or self.defaults
        explicit = explicit and max_tokens  # cut to the context, so the thinking budget leaves room for the answer
        think = think or Think()
        if (s is self.defaults and s.temperature > 0 and self.think_ids and not self.thinks(ids)
                and self.thinks(self.encode([dict(role="user", content="hi")]))):
            s = Sampling(**NO_THINK_SAMPLING, seed=s.seed)  # a reasoning model asked not to think, no sampling given
        budget, room = think.budget, False
        if not budget and explicit and explicit >= ANSWER_ROOM_MIN:  # leave the answer room inside max_tokens
            budget, room = explicit - min(max(ANSWER_RESERVE_MIN, explicit // 4), explicit // 2), True
        rng, ts, res = random.Random(s.seed), TextStream(self.tok, stop), Result(prompt_tokens=len(ids))
        t0 = time.perf_counter()
        if self.dirty:
            self.fed, self.ckpts = [], []
            self.parked.clear()  # the failure may have been memory: keep nothing aside
            self._call(self.eng.reset_all)
        if self.slots > 1:
            self._switch(ids)
        # continue from what the engine's state shares with this prompt; recurrent layers cannot be rewound, so for
        # them the prompt must extend the whole state. At least one token must be fed to get logits.
        top = min(len(self.fed), len(ids) - 1)
        n = next((i for i in range(top) if self.fed[i] != ids[i]), top)
        snaps = not self.rewind and hasattr(self.eng, "snapshot")
        if snaps and n < len(self.fed):  # back to the latest checkpoint this prompt starts with (an agent's next turn)
            ck = self._matching_snapshot(self.ckpts, ids, n)
            if ck:
                self.ckpts = [c for c in self.ckpts if c["pos"] <= ck["pos"]]  # later positions will be overwritten
                self._call(self.eng.restore, ck["snap"])
                n, self.fed = ck["pos"], self.fed[:ck["pos"]]
            else:
                n = 0
        if n and (n == len(self.fed) or self.rewind):
            if n < len(self.fed):
                self._call(self.rewind, n)
                self.fed = self.fed[:n]
            res.reused_tokens = n
        else:
            n, self.fed, self.ckpts = 0, [], []
            self._call(self.eng.reset)
        # a long first message (an agent's instructions and tools) is loaded from disk when saved by an earlier
        # session, else saved when reached
        saveb = None
        b = promptstore.boundary(ids, self.turn_id) if self.store else None
        if (b is None and not n and self.store and self.system_markers
                and self.chunk == self.eng.prefill_chunk):
            # Only save states built from scratch with the same whole-block splits.
            b = promptstore.system_block(ids, self.turn_id, *self.system_markers, self.chunk)
        if b is not None and n < b:
            got = self._call(self.store.load, self.eng, ids[:b])
            if got:
                n, self.fed, self.ckpts = b, list(ids[:b]), []
                res.reused_tokens = b
            else:
                saveb = b
                if got is False:  # a file that did not load: the engine's state is undefined
                    n, self.fed, self.ckpts, res.reused_tokens = 0, [], [], 0
                    self._call(self.eng.reset)
        h = None
        # checkpoint where the generation prompt starts (the last <|im_start|>): the next turn's prompt starts with
        # all before it, whatever the template writes after it (Qwen3-Next-Thinking opens <think> there); else before
        # the prompt's last token
        cut = self._prompt_cut(ids)
        cut = cut if snaps and cut >= CKPT_MIN and cut > n and not any(c["pos"] == cut for c in self.ckpts) else None
        anchor = None
        if (self.prefix_checkpoint and not n and cut and
                not any("chunk" in c for p in self.parked for c in p["ckpts"])):
            # Do not introduce any new prefill split or checkpoint an extension of a partial
            # chunk (including a disk restore, a conversation turn or a forced closing tag).
            # A disk boundary at a complete block does not change prefill splits.
            stop = min(cut - 1, saveb) if saveb else cut - 1
            anchor = (stop // self.chunk) * self.chunk
        prefill = self.eng.prefill
        if (not n and b is None and not self.parked and self.chunk == 4096 and self.max_ctx == 16384
                and len(ids) >= 14000 and getattr(self.eng, "auto_long", False)):
            prefill = self.eng.long_prefill
        while n < len(ids):
            if cancel():
                res.finish_reason = "cancelled"
                yield "done", res
                return
            part = ids[n:min([n + self.chunk] + [c for c in (cut, saveb) if c and c > n])]
            # M-RAM6 1: the previous chunk's logits are never used: dropped before the next chunk, so their lazy graph
            # (the last layer's streams, outputs and expert buffers, ~0.36 GB at 4096 tokens) is not kept alive
            if PT_DROP_LOGITS:
                h = None
            h = self._call(prefill, part)
            self.fed += part
            n += len(part)
            if n == saveb:
                self._call(self.store.save, self.eng, ids[:n])
            if n == anchor:
                snap = self._call(self.eng.snapshot)
                size = self._call(self.eng.cache_bytes, (), [snap])
                if size <= PREFIX_CHECKPOINT_BYTES:
                    self.ckpts.append(dict(pos=n, ids=tuple(ids[:n]), snap=snap, chunk=self.chunk, size=size))
                del snap
            if n == cut:
                regular = [i for i, c in enumerate(self.ckpts) if "chunk" not in c]
                if len(regular) >= CKPT_MAX:
                    self.ckpts.pop(regular[0])
                self.ckpts.append(dict(pos=n, ids=tuple(ids[:n]), snap=self._call(self.eng.snapshot)))
            if n < len(ids):  # FastNext.prefill leaves its last token's cache accounting to the caller
                self._call(self.eng.update_cache)
            yield "prefill", (n, len(ids))
        if cancel():  # B8: cancelled at the last prefill event: no token picked or emitted
            self._call(self.eng.update_cache)  # the prompt's last token's accounting, as after a pick
            res.finish_reason = "cancelled"
            yield "done", res
            return
        tok = self._call(self._pick, h, s, rng)
        self._call(self.eng.update_cache)
        t1 = time.perf_counter()
        res.ttft_s = t1 - t0
        thinking = self.thinks(ids)
        rs = TextStream(self.tok)  # the thinking's text (no stop strings: they apply to the answer)
        first = True  # the answer's first piece: the blank line the model writes after </think> is dropped
        while True:
            if tok in self.eos:
                res.finish_reason = "stop"
                break
            res.completion_tokens += 1
            res.ids.append(tok)
            res.decode_s = time.perf_counter() - t1
            if thinking and tok == self.think_ids[1]:  # end of the thinking
                piece = rs.finish()
                if piece:
                    yield "reasoning", piece
                thinking, res.reasoning_s = False, res.decode_s
            elif thinking:
                res.reasoning_tokens += 1
                piece = rs.push(tok)
                if piece:
                    yield "reasoning", piece
            elif self.think_ids and tok == self.think_ids[0] and res.completion_tokens == 1:
                thinking = True  # a model that opens its thinking itself
            elif self.think_ids and tok in self.think_ids:
                pass  # a stray tag in the answer (not a special token on every tokenizer: it would print)
            else:
                piece = ts.push(tok)
                if first and piece and self.think_ids and res.reasoning_tokens:
                    piece = piece.lstrip()
                first = first and not piece
                if piece:
                    yield "text", piece
                if ts.stopped:
                    res.finish_reason = "stop"
                    break
            if res.completion_tokens >= max_tokens:
                break
            if cancel():
                res.finish_reason = "cancelled"
                break
            cut = None
            if thinking:
                if budget and res.reasoning_tokens >= budget:
                    cut = "room" if room else "tokens"
                elif think.seconds and time.perf_counter() - t1 >= think.seconds:
                    cut = "time"
            wrap = None
            if cut:  # the wrap-up sentence if it leaves room to answer, else only the closing tag (Strata's short form)
                for w in (self.wrap_ids, self.short_ids):
                    if res.completion_tokens + len(w) + 1 < max_tokens:
                        wrap = w
                        break
            if wrap:
                # close the thinking now: feed the last token and the wrap-up as a short prompt, then answer
                piece = rs.finish()
                if piece:
                    yield "reasoning", piece
                said = self.tok.decode(wrap[:wrap.index(self.think_ids[1])], skip_special_tokens=True).strip()
                if said:
                    yield "reasoning", "\n\n" + said
                extra = [tok] + wrap
                for k in range(0, len(extra), self.chunk):
                    if k and cancel():
                        break
                    h = self._call(self.eng.prefill, extra[k:k + self.chunk])
                    self.fed += extra[k:k + self.chunk]
                    if k + self.chunk < len(extra):
                        self._call(self.eng.update_cache)
                else:
                    res.ids += wrap
                    res.completion_tokens += len(wrap)  # the wrap-up is in the context like generated tokens
                    thinking, res.think_cut, res.reasoning_s = False, cut, time.perf_counter() - t1
                if thinking:  # cancelled in the middle of the wrap-up
                    res.ids += self.fed[len(ids) + len(res.ids):]
                    res.finish_reason = "cancelled"
                    break
            else:
                h = self._call(self.eng.step, tok)
                self.fed.append(tok)
            tok = self._call(self._pick, h, s, rng)
            self._call(self.eng.update_cache)
        if thinking:
            piece = rs.finish()
            if piece:
                yield "reasoning", piece
        piece = ts.finish()
        if piece:
            yield "text", piece
        if ts.stopped:
            res.finish_reason = "stop"
        yield "done", res

    def close(self):
        self.eng.close()
