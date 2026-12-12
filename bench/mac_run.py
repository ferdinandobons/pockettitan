"""Mac (Apple Silicon, MLX) speed and quality runs of pockettitan/fast_mlx.py, in the same terms as the PC benches
(bench/fast_run.py: median decode tok/s of 3 x N tokens on the same prompts; bench/fast_quality_decode.py: WikiText-2
decode-mode PPL, chunks of 256 tokens, first half fed exact token by token, second half scored).

    python bench/mac_run.py speed   --model ~/models/Qwen3-30B-A3B-Instruct-2507-4bit --cache_gb 2.5
    python bench/mac_run.py speed   --model ... --cache_gb 2.5 --skip_tau 0.07 --sub_ranks 32
    python bench/mac_run.py quality --model ... --cache_gb 2.5 --chunks 8 [--skip_tau 0.07 --sub_ranks 32]

Every run appends one JSON line to results/mac_runs.jsonl and prints it; send that line back.
"""
import argparse
import json
import os
import math
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROMPTS = {
    "story": "Write a short story about a lighthouse keeper who discovers a message in a bottle.",
    "code": "Write a Python function that parses a CSV file and returns the average of each numeric column, with comments.",
    "explain": "Explain to a high-school student how vaccines train the immune system.",
    # trace domains (PC simulations on Mac traces): code, Italian prose, chat
    "it": "Scrivi un racconto in italiano, lungo e dettagliato, su una famiglia che riapre una vecchia trattoria in un "
          "paese di montagna: i personaggi, le stagioni, i piatti, i dialoghi.",
    "chat": "I'm planning a two-week trip to Japan in spring with my partner. We like food, hiking and quiet places. "
            "Can you help me plan it day by day, with budget tips, and answer as if we were chatting?",
}


def _commit():
    import subprocess
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    d = subprocess.run(["git", "status", "--porcelain", "pockettitan", "bench"], capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parents[1])
    return r.stdout.strip() + ("+dirty" if d.stdout.strip() else "")


def machine():
    def sh(c):
        try:
            return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return dict(chip=sh("sysctl -n machdep.cpu.brand_string"), ram_gb=round(int(sh("sysctl -n hw.memsize") or 0) / 2**30, 1),
                macos=platform.mac_ver()[0], python=platform.python_version())


def wikitext_ids(tok):
    """The PC's text: WikiText-2 test, rows joined with "" (they end in "\\n" already), as the PC and llama.cpp.
    Before 2026-12-10 this joined with "\\n" (double newlines): Mac PPLs from then compare only with each other."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    return tok.encode("".join(pd.read_parquet(f)["text"]))


_GPU_SAMPLER = r"""
import os, re, subprocess, sys, time
parent = os.getppid()
while os.getppid() == parent:  # ends with the run, also if the run dies
    try:
        o = subprocess.run(["/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
                           capture_output=True, text=True, timeout=5).stdout
        m = re.search(r'"Device Utilization %"=(\d+)', o)
        if m:
            sys.stdout.write("%.3f %s\n" % (time.time(), m[1]))
            sys.stdout.flush()
    except Exception:
        pass
    time.sleep(0.25)
"""


class GpuUtil:
    """GPU idle proxy (phase 0, counter 6). MLX has no GPU timestamps; the driver's "Device Utilization %"
    (IOAccelerator PerformanceStatistics, read with ioreg: no sudo, nothing installed) is the share of the last
    ~0.25 s the GPU was busy, for the whole system (the window server included: an upper bound on the engine's GPU
    use, so 100 - it is a lower bound on the idle share the engine leaves). Sampled 4 times a second by a small
    child process (the engine's process forks nothing and runs no extra thread); result(): mean over the decodes."""

    def __init__(self):
        import tempfile
        self.out = tempfile.TemporaryFile("w+")
        self.proc = subprocess.Popen([sys.executable, "-S", "-c", _GPU_SAMPLER], stdout=self.out,
                                     stderr=subprocess.DEVNULL)

    def result(self, windows):
        self.proc.kill()
        self.proc.wait()
        self.out.seek(0)
        rows = [ln.split() for ln in self.out.read().splitlines()]
        self.out.close()
        s = [(float(r[0]), float(r[1])) for r in rows if len(r) == 2]
        # a sample covers the interval before it: those from 0.5 s into a decode on, so none reaches into the prompt
        v = [u for t, u in s if any(t0 + 0.5 <= t <= t1 for t0, t1 in windows)]
        if not v:
            return dict(gpu_util_pct=None, gpu_idle_pct=None, gpu_util_samples=0)
        m = sum(v) / len(v)
        return dict(gpu_util_pct=round(m, 1), gpu_idle_pct=round(100 - m, 1), gpu_util_samples=len(v))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("speed", "quality"))
    p.add_argument("--model", required=True)
    p.add_argument("--cache_gb", type=float, default=1.5)
    p.add_argument("--skip_tau", type=float)
    p.add_argument("--sub_ranks", type=int, default=0)
    p.add_argument("--prefill_tau", type=float)
    p.add_argument("--no_prefetch", action="store_true")
    p.add_argument("--slabs", help="C9: per-layer expert slabs from this JSON (mac_assets/c8_slots_per_layer.json)")
    p.add_argument("--slot_pool", action="store_true", help="C10b: reuse a free expert buffer up to 25 %% larger")
    p.add_argument("--mem_log", help="M-RAM4: write MLX active/peak/cache memory every 5 s to this JSON-lines file")
    p.add_argument("--prof", action="store_true", help="C10: host ms per token by section of StreamMoE (T=1 decode)")
    p.add_argument("--keep_warm", action="store_true", help="C7(b): a thread keeps the GPU busy with a tiny matmul in "
                   "a loop on its own stream (does a warm GPU answer the per-layer sync faster?)")
    p.add_argument("--warm_sleep_ms", type=float, default=0.3, help="keep_warm: pause between two of its evals (0 = "
                   "a tight loop: it takes a core and GPU time from the decode)")
    p.add_argument("--partial_guess", action="store_true", help="C6: layer i+1's guess after layer i's resident "
                   "experts (P20 rung c; one more sync per layer)")
    p.add_argument("--threads", type=int, default=4)  # E68
    p.add_argument("--plane_theta", type=float, help="3-bit reads under this weight (needs python -m pockettitan.planes MODEL)")
    p.add_argument("--look", type=int, default=1, help="prefetch guesses for the next LOOK layers")
    p.add_argument("--no_preload", action="store_true")
    p.add_argument("--profile", help="warm start: preload this profile's most used experts; updated at the end")
    p.add_argument("--prompt", default="code")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--chunks", type=int, default=8)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--save_nll", help="per-token NLL .npy (paired comparisons)")
    p.add_argument("--name", default="")
    p.add_argument("--prefetch_tau", type=float, help="M5: prefetch only guesses with router weight >= this")
    p.add_argument("--no_hc_guess", action="store_true", help="A4 off: guess the next layer from this layer's MoE input")
    p.add_argument("--exact_slots", action="store_true", help="M6: GGUF experts in buffers of their own size, cache bounded by bytes")
    p.add_argument("--decay", type=float, default=0.95, help="LFU decay per token (phase 0 ABAB: 0.95 reads 7 %% less than 0.98)")
    p.add_argument("--switch_interval", type=float, help="sys.setswitchinterval (phase 0: 5e-4)")
    p.add_argument("--prefetch_classes", action="store_true", help="point 7: sure/weak guesses on one priority queue (depth 2)")
    p.add_argument("--probation", action="store_true", help="point 7: unasked guessed experts are evicted first")
    p.add_argument("--trace", help="save the decode routing (layer, position, experts, weights, router probs) to this .npz")
    p.add_argument("--guess_log", type=int, default=0, help="measure guess precision 1..D layers ahead (no reads)")
    p.add_argument("--gguf", help="routed experts from this GGUF file (M4: only the DASLab experts)")
    p.add_argument("--soak", type=float, help="speed: one continuous decode of this many seconds (goal: >= 600), "
                   "tok/s per 60 s window, thermal drift, swap-outs (vm_stat)")
    p.add_argument("--matched", action="store_true", help="record same-token checkpoints for timed text runs")
    p.add_argument("--soak_text", help="soak: decode this file's tokens one by one (teacher forcing; the first 64 are "
                   "the prompt) instead of greedy picks: the same sequence for every model")
    p.add_argument("--ngram_gguf", help="the n-gram rows from DASLab's n-gram GGUF (Q8_0)")
    p.add_argument("--skeleton", action="store_true", help="build the model without the MLX weights (as with none on disk)")
    p.add_argument("--dense", action="store_true", help="C1: the non-expert tensors from the GGUF too (the final model)")
    p.add_argument("--gpu_util", action="store_true",
                   help="sample the GPU's Device Utilization %% (ioreg, system-wide) during the decode -> gpu_idle_pct")
    a = p.parse_args()
    if a.matched and not (a.what == "speed" and a.soak and a.soak > 0 and a.soak_text):
        p.error("--matched requires speed, positive --soak and --soak_text")
    gpu = GpuUtil() if a.gpu_util and a.what == "speed" else None  # started before MLX: a small child process

    import mlx.core as mx
    import numpy as np
    from pockettitan.fast_mlx import GUESS_W_EDGES, WAIT_EDGES, MacEngine
    t0 = time.time()
    eng = MacEngine(a.model, cache_gb=a.cache_gb, skip_tau=a.skip_tau, sub_ranks=a.sub_ranks, gguf=a.gguf, prefetch_tau=a.prefetch_tau, exact_slots=a.exact_slots, hc_guess=not a.no_hc_guess, dense_gguf=a.dense or None, ngram_gguf=a.ngram_gguf, skeleton=a.skeleton, decay=a.decay,
                    switch_interval=a.switch_interval, guess_log=max(a.guess_log, 2) if a.trace else a.guess_log,  # C3: both depths' candidates
                    prefetch_classes=a.prefetch_classes, probation=a.probation,
                    prefill_tau=a.prefill_tau, prefetch=not a.no_prefetch, threads=a.threads,
                    plane_theta=a.plane_theta, look=a.look, preload=not a.no_preload,
                    profile=a.profile, slabs=a.slabs)
    load_s = time.time() - t0
    eng.partial_guess = a.partial_guess
    eng.prof = {} if a.prof else None
    if a.mem_log:  # M-RAM4: MLX's own numbers over time (allocator counters: read from another thread)
        import threading
        stop_mem = threading.Event()

        def mem_log(f=open(a.mem_log, "w")):
            g = lambda n: getattr(mx, n, None) or getattr(mx.metal, n)  # noqa: E731
            while not stop_mem.wait(5.0):
                f.write(json.dumps(dict(t=round(time.time(), 2), active_gb=round(g("get_active_memory")() / 1e9, 3),
                                        peak_gb=round(g("get_peak_memory")() / 1e9, 3),
                                        cache_gb=round(g("get_cache_memory")() / 1e9, 3))) + "\n")
                f.flush()
        threading.Thread(target=mem_log, daemon=True).start()
    eng.slot_pool = a.slot_pool
    warm_stop = None
    if a.keep_warm:  # C7(b)
        import threading
        warm_stop, warm_n, pause = threading.Event(), [0], a.warm_sleep_ms / 1e3

        def _warm():
            # everything of this thread on a stream made in it (MLX streams and their Metal queue belong to the
            # thread that made them), its arrays too: nothing shared with the engine's graphs. mx.eval frees the GIL
            with mx.stream(mx.new_stream(mx.gpu)):
                wx, ww = mx.ones((1, 256), mx.bfloat16), mx.ones((256, 256), mx.bfloat16)
                mx.eval(wx, ww)
                while not (warm_stop.wait(pause) if pause > 0 else warm_stop.is_set()):
                    mx.eval(wx @ ww)
                    warm_n[0] += 1
        warm_thread = threading.Thread(target=_warm, daemon=True)
        warm_thread.start()
    s0, b0 = dict(eng.stats), eng.file.bytes_read
    res = dict(name=a.name or f"mac_{a.what}", machine="mac", **machine(), model=Path(a.model).name, what=a.what,
               cache_gb=a.cache_gb, slabs=a.slabs, partial_guess=a.partial_guess, keep_warm=a.keep_warm, skip_tau=a.skip_tau, sub_ranks=a.sub_ranks, plane_theta=a.plane_theta, look=a.look,
               preload=not a.no_preload, load_s=round(load_s, 1),
               resident_gb=round(eng.resident_gb, 2), cached_experts=len(eng.cache),
               cache_real_gb=round(sum(eng._slot_bytes(k) for k in eng.cache) / 1e9, 3),
               env={k: os.environ.get(k) for k in ("PT_SPEC_OUT", "PT_ALLOC_GB", "PT_CLEAR_CHUNK", "PT_DROP_LOGITS", "PT_AFFINE_CACHE_MB",
                    "PT_AFFINE_REPLACE", "PT_EARLY_SHARED", "PT_SLICE_ROUTER", "PT_OVERLAP_GRAPH",
                    "PT_SLOT_DISTANCE", "PT_ROTATE_SLOTS", "PT_PREFETCH_HISTORY", "PT_SINGLE_JOIN", "PT_PACKED_PREFILL", "PT_EVAL_CONV", "PT_WIRED_EXTRA_GB", "MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER", "MLX_METAL_FAST_SYNCH", "PT_BUSY_PCORE")})
    if a.trace:
        eng.trace, eng.rtrace = [], []
        eng.file.events = []  # C3: every part read (enqueue, start, end, bytes, offset, class)
        ng_readers = [l.ple.ngram for l in eng.model.layers if getattr(l, "ple", None) is not None and l.ple.ngram is not None] \
            if hasattr(eng.model, "layers") else []
        for g in ng_readers:
            g.events = []
    if a.what == "speed" and a.soak:
        import subprocess

        def swapouts():
            for ln in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines():
                if ln.startswith("Swapouts"):
                    return int(ln.split(":")[1].strip(" ."))
            return -1

        def memstat():  # C2(b): memory pressure and the compressor, at the start and the end of the soak
            v, pg = {}, 16384
            for ln in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines():
                k, _, x = ln.partition(":")
                if x.strip(" .").isdigit():
                    v[k.strip('"')] = int(x.strip(" ."))
                elif "page size of" in x:  # the header: "(page size of 16384 bytes)"; 4096 on Intel
                    pg = int(x.split("page size of")[1].split()[0])
            mp = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip().splitlines()
            return dict(compressed_gb=round(v.get("Pages occupied by compressor", 0) * pg / 1e9, 3),
                        stored_in_compressor_gb=round(v.get("Pages stored in compressor", 0) * pg / 1e9, 3),
                        swapins=v.get("Swapins"), swapouts=v.get("Swapouts"),
                        file_backed_gb=round(v.get("File-backed pages", 0) * pg / 1e9, 3),
                        memory_pressure=mp[-1] if mp else None)
        res["mem_start"] = memstat()
        sw0, marks, tw = swapouts(), [], time.time()
        if a.soak_text:
            tids = eng.tok.encode(Path(a.soak_text).read_text())
            g = eng.generate(eng.tok.decode(tids[:64]), 10 ** 9, chat=False, stop_s=a.soak, marks=marks,
                             forced=tids[64:])
            res["soak_text"], res["soak_text_tokens"] = a.soak_text, len(tids)
        else:
            g = eng.generate(PROMPTS.get(a.prompt, a.prompt), 10 ** 9, stop_s=a.soak, ignore_eos=True, marks=marks)
        g["decode_window"] = [tw + g["ttft_s"], time.time()]  # read by --gpu_util below
        sw1 = swapouts()
        res["mem_end"] = memstat()
        if a.matched:
            from bench.mac_matched import checkpoints
            res["matched"] = checkpoints(tids, marks)
            offset = time.time() - time.perf_counter()
            res["marked_interval"] = [offset + marks[0][0], offset + marks[-1][0]]
        from pockettitan import gguf_dense
        res["gguf_nocache"] = gguf_dense.NOCACHE  # M-NC; the experts are always read with F_NOCACHE (BlobFile direct)
        if not marks:  # stop_s shorter than one token
            marks.append((time.perf_counter(), eng.file.bytes_read, g["tokens"]))
        t0_, wins, j = marks[0][0], [], 0
        while True:  # 60 s windows of the decode: tok/s and MB/token per window
            e = next((k for k in range(j, len(marks)) if marks[k][0] - marks[j][0] >= 60), None)
            if e is None:
                break
            dt, dn = marks[e][0] - marks[j][0], marks[e][2] - marks[j][2]
            wins.append(dict(t_s=round(marks[j][0] - t0_, 1), tok_s=round(dn / dt, 3),
                             mb_per_token=round((marks[e][1] - marks[j][1]) / 1e6 / dn, 1)))
            j = e
        h = len(wins) // 2
        runs = [g]
        res.update(soak_s=a.soak, decode_s=round(marks[-1][0] - t0_, 1), tokens=g["tokens"], prompt=a.prompt,
                   ttft_s=round(g["ttft_s"], 2), mean_tok_s=round(g["decode_tok_s"], 3),
                   median_tok_s=round(statistics.median(w["tok_s"] for w in wins), 3) if wins else None, windows=wins,
                   drift_pct=round(100 * (statistics.median(w["tok_s"] for w in wins[h:]) /
                                          statistics.median(w["tok_s"] for w in wins[:h]) - 1), 2) if h else None,
                   swapouts_delta=sw1 - sw0 if min(sw0, sw1) >= 0 else None, sample=g["text"][:300])
    elif a.what == "speed":
        runs = []
        for r in range(a.repeats):
            if r:
                eng.reset_all()  # every repeat starts from the same cache, as the PC's benchmark
            tw = time.time()
            g = eng.generate(PROMPTS.get(a.prompt, a.prompt), a.tokens, verbose=r == 0)
            g["decode_window"] = [tw + g["ttft_s"], time.time()]
            if r == 0:
                print()
            runs.append(g)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in g.items() if k != "text"}, default=lambda o: o.tolist()), flush=True)
        res.update(median_tok_s=round(statistics.median(x["decode_tok_s"] for x in runs), 3),
                   tok_s=[round(x["decode_tok_s"], 3) for x in runs], ttft_s=[round(x["ttft_s"], 2) for x in runs],
                   tokens=a.tokens, prompt=a.prompt, sample=runs[0]["text"][:300],
                   text_sha256=__import__("hashlib").sha256(runs[0]["text"].encode()).hexdigest())
    else:
        ids = wikitext_ids(eng.tok)
        half, nll, cnt, dec_s, dec_n, tok_nll = a.ctx // 2, 0.0, 0, 0.0, 0, []
        tau = eng.skip_tau
        for c in range(a.chunks):
            x = ids[c * a.ctx:(c + 1) * a.ctx]
            cache = eng.new_cache()
            eng.skip_tau = None
            for n, t in enumerate(x[:half]):  # exact (or prefill_tau) token by token, as on the PC
                eng.skip_tau = eng.prefill_tau if n + 1 < half else None
                lg = eng.forward([t], cache, decoding=True)
                eng.end_token()
            eng.skip_tau = tau
            td = time.perf_counter()
            for i in range(half, a.ctx):
                if i > half:  # targets half+1..ctx-1, as llama-perplexity and P10 (255 per chunk of 512)
                    lp = lg.astype(mx.float32) - mx.logsumexp(lg.astype(mx.float32))
                    v = -float(lp[x[i]].item())
                    nll += v
                    cnt += 1
                    tok_nll.append(v)
                if i + 1 < a.ctx:
                    lg = eng.forward([x[i]], cache, decoding=True)
                    eng.end_token()
                    dec_n += 1
            dec_s += time.perf_counter() - td
            print(f"  chunk {c + 1}/{a.chunks} ppl={math.exp(nll / cnt):.4f} decode {dec_n / dec_s:.2f} tok/s", flush=True)
        res.update(ppl=round(math.exp(nll / cnt), 4), ppl_tokens=cnt, decode_tok_s=round(dec_n / dec_s, 3),
                   chunks=a.chunks, ctx=a.ctx)
        if a.save_nll:
            np.save(a.save_nll, np.array(tok_nll, dtype=np.float32))
    if a.what == "speed":  # decode only (the prompt's reads are not per-token costs)
        d = {k: sum(g["decode_stats"][k] for g in runs) for k in runs[0]["decode_stats"] if k != "diag"}
    else:
        d = {k: eng.stats[k] - s0.get(k, 0) for k in eng.stats}
        d["bytes_read"] = eng.file.bytes_read - b0
    res["prefetch_history"] = {k: v for k, v in d.items() if k.startswith("prefetch_history_")}
    res["experimental_calls"] = {k: d.get(k, 0) for k in ("overlap_graph_experts", "early_shared_calls", "slice_router_calls")}
    n = max(1, d["tokens"])
    u = max(1, d["uses"])
    if eng.prof:  # C10: per decode token = per 40 layer calls (the profile counts every T=1 decode call)
        nt = eng.prof.get("layer_calls", 0) / len(eng.blocks)
        res["prof_ms_per_token"] = {k: round(1e3 * v / nt, 2) for k, v in eng.prof.items() if k != "layer_calls"}
        res["prof_tokens"] = round(nt, 1)
    res["slab_overflow_per_token"] = round(d.get("slab_overflow", 0) / n, 3)
    res["slot_bigger_per_token"] = round(d.get("slot_bigger", 0) / n, 2)
    res.update(spec_made_per_token=round(d.get("spec_made", 0) / n, 2), spec_used_per_token=round(d.get("spec_used", 0) / n, 2),
               slot_distance_drops=d.get("slot_distance_drops", 0), slot_rotated=d.get("slot_rotated", 0),
               slot_new_per_token=round(d.get("slot_new", 0) / n, 2), slot_reused_per_token=round(d.get("slot_reused", 0) / n, 2),
               slot_new_ms_per_token=round(1e3 * d.get("slot_new_s", 0.0) / n, 2),
               spec_res_missed_per_token=round(d.get("spec_res_missed", 0) / n, 2),
               routed_nonres_per_token=round(d.get("routed_nonres", 0) / n, 2))
    if getattr(eng, "spec_layer", None):  # C11, per layer over the whole run: speculated, used, resident not speculated,
        res["spec_layer"] = {i: v for i, v in sorted(eng.spec_layer.items())}  # routed not resident
    res.update(ssd_mb_per_token=round(d["bytes_read"] / 1e6 / n, 1), io_wait_ms_per_token=round(1e3 * d["io_wait_s"] / n, 1),
               gpu_wait_ms_per_token=round(1e3 * d["gpu_wait_s"] / n, 1), host_ms_per_token=round(1e3 * d["host_s"] / n, 1),
               hit_pct=round(100 * d["hitB"] / u, 1), prefetch_used_pct=round(100 * d["prefetch_used"] / u, 1),
               miss_pct=round(100 * d["missC"] / u, 1),
               prefetch_per_token=round(d["prefetch"] / n, 2), prefetch_used_per_token=round(d["prefetch_used"] / n, 2),
               prefetch_wasted_per_token=round(d["prefetch_wasted"] / n, 2),
               prefetch_sure_per_token=round(d.get("prefetch_sure", 0) / n, 2), prefetch_weak_per_token=round(d.get("prefetch_weak", 0) / n, 2),
               prefetch_cancelled_per_token=round(d.get("prefetch_cancelled", 0) / n, 2),
               prefetch_promoted_per_token=round(d.get("prefetch_promoted", 0) / n, 2), miss_per_token=round(d["missC"] / n, 2),
               prefetch_unused_end=d.get("prefetch_unused_end"),
               partial_guess_per_token=round(d.get("partial_guess", 0) / n, 2),  # C6: layers guessed after their resident experts
               partial_guess_ms_per_token=round(1e3 * d.get("partial_guess_s", 0.0) / n, 2),  # ... and the second sync's wait
               prompt_mb=[round(g["decode_stats"]["prompt_bytes"] / 1e6, 1) for g in runs] if a.what == "speed" else None,
               skipped_per_token=round(d["skipped"] / n, 1),
               substituted_per_token=round(d["substituted"] / n, 1),
               peak_mlx_gb=round((mx.get_peak_memory() if hasattr(mx, "get_peak_memory") else mx.metal.get_peak_memory()) / 1e9, 2),
               peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),  # bytes on macOS
               wall_s=round(time.time() - t0, 1), decay=a.decay, switch_interval=a.switch_interval)
    if a.what == "speed":
        dg = {k: sum(g["decode_stats"]["diag"][k] for g in runs) for k in runs[0]["decode_stats"]["diag"]}
        wall = sum((g["tokens"] - 1) / g["decode_tok_s"] for g in runs if g["decode_tok_s"])
        res.update(disk_busy_pct=round(100 * d["disk_busy_s"] / wall, 1) if wall else None,  # upper bound (GIL)
                   ssd_mb_per_s=round(d["bytes_read"] / 1e6 / wall, 1) if wall else None,
                   wait_ms_per_token_by_layer=[round(v / n, 2) for v in dg["wait_ms"]],
                   wait_hist_edges_ms=WAIT_EDGES.tolist(),
                   wait_hist=dg["wait_hist"].sum(0).tolist(), wait_hist_by_layer=dg["wait_hist"].tolist())
        if gpu:
            res.update(gpu.result([g["decode_window"] for g in runs]))
        if a.guess_log:
            res.update(guess_prec_by_rank=(dg["g_rank_hit"] / np.maximum(1, dg["g_rank_n"])).round(4).tolist(),
                       guess_n_by_rank=dg["g_rank_n"].tolist(),
                       guess_w_edges=GUESS_W_EDGES.tolist(),
                       guess_prec_by_w=(dg["g_w_hit"] / np.maximum(1, dg["g_w_n"])).round(4).tolist(),
                       guess_n_by_w=dg["g_w_n"].tolist())
    if a.trace and eng.trace:
        t = eng.trace
        hc = next((x[5].shape[0] for x in t if x[5] is not None), 4)  # hyper-connection streams
        # C3: the last layers have fewer depths ahead (layer L-2: one, L-1: none): padded to [M, D, k], ids -1, weights 0
        cands = [x[9] if len(x) > 9 else [] for x in t]
        cD = max((len(c) for c in cands), default=0)
        ck = max((len(d[0]) for c in cands for d in c), default=len(t[0][2]))
        cand_ids, cand_w = np.full((len(t), cD, ck), -1, np.int16), np.zeros((len(t), cD, ck), np.float32)
        for m, c in enumerate(cands):
            for d, (ci, cw) in enumerate(c):
                cand_ids[m, d, :len(ci)], cand_w[m, d, :len(cw)] = ci, cw
        parts_ev = [list(e) for e in list(eng.file.events or [])]  # a copy: the reader threads still write t_start / t_end
        np.savez_compressed(a.trace, layer=np.array([x[0] for x in t], np.int16), pos=np.array([x[1] for x in t], np.int32),
                            experts=np.array([x[2] for x in t], np.int16), weights=np.array([x[3] for x in t], np.float32),
                            probs=np.stack([x[4] for x in t]), model=Path(a.model).name, gguf=str(a.gguf or ""),
                            prompt=a.prompt, note="decode only; pos = engine token counter (runs separated by its jumps)",
                            # idea 4a: next layer's router logits per HC stream (layer 39: none, zeros)
                            stream_logits=np.stack([x[5] if x[5] is not None else np.zeros((hc, x[4].size), np.float16) for x in t]),
                            # times, perf_counter_ns: layer start (routing graph built), after the routing sync, reads waited
                            t_layer=np.array([x[6:9] for x in t], np.int64),
                            # one row per expert read: layer, expert, token, t_submit, t_done, t_request, bytes,
                            # class (0 demand, 1 guess / sure, 2 weak), cancelled (1 dropped guess, 2 guess whose
                            # queued parts became demand reads), t_ready (0 = did not happen)
                            reads=np.array(eng.rtrace, np.int64).reshape(-1, 10),
                            # C3: the moment each layer asked for its experts (before its demand reads were submitted)
                            t_need=np.array([x[10] if len(x) > 10 else 0 for x in t], np.int64),
                            # C3: candidates of depths 1..D (router of layer i+d on layer i's streams), read or not
                            # (unsorted, the router's top-k; layers with fewer depths ahead: ids -1, weights 0)
                            cand_ids=cand_ids, cand_w=cand_w,
                            # C3.1: the I/O wait of each layer call (reads waited for after its routing sync), ns
                            wait_ns=np.array([x[11] if len(x) > 11 else 0 for x in t], np.int64),
                            # C3: one row per part read (BlobFile): t_enqueue, t_start, t_end, bytes, file offset, class
                            # (0 demand, 1 guess / sure, 2 weak); offsets map to (layer, expert, gate/up/down) via the
                            # GGUF layout (mac_assets/daslab_iq3xxs_layout.json). t_start 0: cancelled while queued (a part
                            # queued again as a demand read is a new row); t_end 0 with t_start: still running at the save
                            parts=np.array(parts_ev, np.int64).reshape(-1, 6),
                            # C3: n-gram (PLE) reads per call: t_start, t_done, rows, bytes
                            ngram=np.array([e for g in ng_readers for e in g.events], np.int64).reshape(-1, 4),
                            config=json.dumps(dict(cache_gb=a.cache_gb, exact_slots=a.exact_slots, decay=a.decay,
                                                   prefetch=not a.no_prefetch, prefetch_classes=a.prefetch_classes,
                                                   probation=a.probation, look=eng.look, dense=a.dense,
                                                   threads=a.threads, tokens=a.tokens, repeats=a.repeats,
                                                   # C3.1: reads in flight at most (one pread per reader thread):
                                                   # one queue of io_sched threads, or (io_sched 0) BlobFile's two
                                                   # pools, `threads` demand reads + `threads` guesses at once
                                                   qd=eng.file.sched or 2 * a.threads, io_sched=eng.file.sched, gguf_parts=bool(a.gguf),
                                                   kv_bits=8, engine_commit=_commit())))
        res["trace"] = a.trace
    if warm_stop is not None:
        warm_stop.set()
        warm_thread.join(5)  # no eval of it running while the engine and the interpreter shut down
        res["keep_warm_evals"], res["warm_sleep_ms"] = warm_n[0], a.warm_sleep_ms  # 0 evals: the thread died
    eng.close()
    res["wired_gb"] = getattr(eng, "wired_gb", None)  # F1
    gd = sys.modules.get("pockettitan.gguf_dense")
    res["affine_cache_mb"] = round(gd._AFF["used"] / 2**20, 1) if gd is not None else None  # D1
    line = json.dumps(res)
    print(line)
    out = ROOT / "results" / "mac_runs.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
