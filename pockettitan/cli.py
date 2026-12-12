"""Command line: pockettitan [doctor | pack | run | serve]  (docs/USAGE.md).

Imports are lazy: --help and doctor need only the standard library. The OpenAI-compatible server is here too.
"""
import argparse
import contextlib
import functools
import ctypes
import dataclasses
import ipaddress
import json
import math
import os
import platform
import select
import shutil
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pockettitan import agentapi
from pockettitan import autoconfig as ac
from pockettitan import chatui as ui
from pockettitan import generate as g, gguf_index
from pockettitan.generate import UserError


def eprint(*a, **k):
    k.setdefault("flush", True)  # callers may pass flush themselves (the thinking stream did: TypeError)
    print(*a, file=sys.stderr, **k)


# --------------------------------------------------------------------------------------------------- set-up ----
def options(a):
    return g.Options(**{f.name: getattr(a, f.name) for f in dataclasses.fields(g.Options)})


def debug():
    if os.environ.get("POCKETTITAN_DEBUG"):
        traceback.print_exc()


def need_model(a):
    if not a.model:
        raise UserError("give the model directory with --model (or the POCKETTITAN_MODEL environment variable)")
    return a.model


@gguf_index.loading()
def prepare(a):
    """Check platform and model, choose settings, load -> Session."""
    prepare.t0 = time.perf_counter()
    path, hw = need_model(a), g.probe_hw()
    pf = g.check_platform(hw)
    if pf["problems"]:
        raise UserError("this machine cannot run the engine:\n  - " + "\n  - ".join(pf["problems"]))
    m = g.check_model(path, pf["engine"])
    if m["problems"]:
        raise UserError(f"{path} cannot be used:\n  - " + "\n  - ".join(m["problems"]))
    if m["unpacked"]:
        raise UserError(m["unpacked"])
    st, pl, _, why = g.configure(hw, m, pf["engine"], options(a))
    if st is None:
        raise UserError(f"no configuration fits: {why}\n  (free some memory, or set --vram-gb and --ram-gb yourself)")
    if why:
        eprint(f"warning: using your --vram-gb / --ram-gb although the planner finds no room: {why}")
    brief_ = getattr(a, "cmd", None) is None and not getattr(a, "verbose", False)  # the chat starts with 3 lines
    if brief_:
        g.ENGINE_LOG = False
        if pf["status"] != "tested":
            eprint("warning:", *pf["notes"])
        st_ = ui.Style(sys.stderr)
        title = "PocketTitan / " + m["id"]
        eprint(st_.c(ui.BOLD + ui.CYAN, "PocketTitan") + (" / " if len(title) <= st_.width() else "\n") + m["id"])
        with ui.loading(st_):
            return g.load(m, st)
    if pf["status"] != "tested":
        eprint("warning:", *pf["notes"])
    if not a.quiet:
        for w in pl.get("warnings", ()):
            eprint("warning:", w)
        eprint("settings:", " ".join(f"{k}={v}" for k, v in st.items()))
        eprint("loading (the whole model, held in memory) ..." if m.get("dense") else
               "loading (fills the expert cache from disk: up to a minute on a SATA SSD) ...")
    return g.load(m, st)


def sampling(a, d):
    o = {k: getattr(a, k) for k in ("temperature", "top_p", "top_k", "seed") if getattr(a, k) is not None}
    return dataclasses.replace(d, **o) if o else d  # d itself: the session may use its no-thinking defaults


def stats_line(r):
    reused = f" ({r.reused_tokens} reused)" if r.reused_tokens else ""
    thought = ""
    if r.reasoning_tokens:
        cut = {"tokens": ", cut by the thinking budget", "time": ", cut by --thinking-time",
               "room": ", cut to leave room for the answer"}.get(r.think_cut, "")
        thought = f" ({r.reasoning_tokens} thinking{cut})"
    total = r.ttft_s + r.decode_s
    return (f"[{r.prompt_tokens} prompt tokens{reused}, first token {r.ttft_s:.1f} s; {r.completion_tokens} tokens"
            f"{thought} at {r.tok_s:.2f} tok/s; total {total:.1f} s; {r.finish_reason}]")




def think_of(a):
    return g.Think(a.think, a.think_budget, a.think_time)


DIM, RESET, BOLD, CYAN = "\x1b[2m", "\x1b[0m", "\x1b[1m", "\x1b[36m"


def _ansi_ok(stream):
    """Can this terminal show dim text? Turns on VT processing on Windows consoles."""
    if not stream.isatty() or os.environ.get("NO_COLOR"):
        return False
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h, mode = k.GetStdHandle(-12), ctypes.c_uint32()  # stderr
            return bool(k.GetConsoleMode(h, ctypes.byref(mode)) and k.SetConsoleMode(h, mode.value | 4))
        except Exception:  # noqa: BLE001
            return False
    return True


@contextlib.contextmanager
def ctrl_c():
    """Ctrl-C sets a flag polled between tokens: an exception in the middle of an engine step would leave its cache
    tables inconsistent. A second Ctrl-C interrupts at once."""
    flag = threading.Event()

    def handler(*_):
        if flag.is_set():
            raise KeyboardInterrupt
        flag.set()
    old = signal.signal(signal.SIGINT, handler)
    try:
        yield flag
    finally:
        signal.signal(signal.SIGINT, old)


def generate(sess, ids, a, show_progress):
    """Stream one answer -> (text, reasoning, Result). The answer goes to standard output; the thinking to standard
    error (dimmed, or only a counter with --hide-thinking), so a pipe receives only the answer."""
    text, thought, res, n = [], [], None, 0
    dim = _ansi_ok(sys.stderr)
    hide = a.hide_thinking or a.quiet
    with ctrl_c() as flag:
        for kind, v in sess.stream(ids, a.max_tokens, sampling(a, sess.defaults), cancel=flag.is_set, think=think_of(a)):
            if kind == "prefill" and show_progress:
                eprint(f"\rreading prompt {v[0]}/{v[1]}", end="" if v[0] < v[1] else "\r" + " " * 40 + "\r")
            elif kind == "reasoning":
                if not thought and not hide:
                    eprint((DIM if dim else "") + "thinking:", end="\n")
                thought.append(v)
                n += 1
                if hide and show_progress:
                    eprint(f"\rthinking... {n}", end="")
                elif not hide:
                    eprint((DIM + v + RESET) if dim else v, end="", flush=True)
            elif kind == "text":
                if thought and not text:
                    eprint("\r" + " " * 30 + "\r" if hide else "\n" + ("" if dim else "--- answer ---"))
                text.append(v)
                print(v, end="", flush=True)
            elif kind == "done":
                res = v
    print(flush=True)
    return "".join(text), "".join(thought), res


# ------------------------------------------------------------------------------------------------- commands ----
def cmd_doctor(a):
    hw = g.probe_hw()
    pf = g.check_platform(hw)
    out = dict(os=platform.system(), machine=platform.machine(), python=platform.python_version(), hw=hw,
               torch=g.torch_build(), platform=pf, model=None, settings=None, reason=None)
    ok, pl, mi = not pf["problems"], None, None
    if a.model:
        try:
            m = g.check_model(a.model, pf["engine"] or "fast")
            out["model"] = dict(id=m["id"], problems=m["problems"], unpacked=m["unpacked"])
            ok = ok and not m["problems"] and not m["unpacked"]
            if not m["problems"] and pf["engine"]:
                out["settings"], pl, mi, out["reason"] = g.configure(hw, m, pf["engine"], options(a), a.disk_test)
                ok = ok and out["settings"] is not None
                if m.get("gsq") and a.disk_test:
                    try:
                        out["disk"] = ac.probe_disk(m["gsq"]["gguf"], 1 << 20, sample_mb=64)
                    except (ValueError, OSError) as exc:
                        out["disk_error"] = str(exc)
                        ok = False
        except UserError as e:
            out["reason"], ok = str(e), False
    out["ok"] = ok
    if a.json:
        print(json.dumps(out, indent=1, default=str))
        return 0 if ok else 1
    r, gp, c, t = hw["ram"], hw["gpu"], hw["cpu"], out["torch"]
    print(f"system    {out['os']} {out['machine']}, Python {out['python']}")
    print(f"RAM       {r['avail_gb']:.1f} GB available of {r['total_gb']:.1f}")
    print("GPU       " + (f"{gp['name']}, {gp['free_gb']:.1f} GB free of {gp['total_gb']:.1f}" if gp["kind"] == "cuda"
                          else gp["name"] or "none found"))
    print(f"CPU       {c['physical']} cores" + "".join(f", {k}" for k in ("avx2", "avx512", "neon") if c[k]))
    print("torch     " + (f"{t['version']} (CUDA {t['cuda'] or 'no'})" if t else "not installed"))
    print(f"platform  {pf['status'].upper()}" + (f" (engine: {pf['engine']})" if pf["engine"] else ""))
    for p in pf["problems"]:
        print("  PROBLEM:", p)
    for n in pf["notes"]:
        print("  note:", n)
    if not a.model:
        print("model     none given (add --model DIR to check a model and see the chosen plan)")
    elif out["model"]:
        om = out["model"]
        print(f"model     {om['id']}: " + ("cannot run" if om["problems"] else "supported"))
        for p in om["problems"]:
            print("  PROBLEM:", p)
        if om["unpacked"]:
            print(f"  TO DO: {om['unpacked']}")
    if "disk" in out:
        print(f"disk      {out['disk']['gbps']:.2f} GB/s (random reads from main GGUF)")
    if "disk_error" in out:
        print("  PROBLEM: disk test failed:", out["disk_error"])
    if pl and mi and (out["settings"] or {}).get("gsq"):
        print(f"memory    GSQ skeleton {mi['resident_gb']} GB + KV cache {mi['kv_gb']} GB "
              f"+ expert cache {pl['ram_gb']} GB")
    elif pl and mi:
        print("\n-- automatic plan " + "-" * 60)
        ac.report(hw, mi, pl)
        print("-" * 78)
    if out["settings"] and out["settings"].get("engine") == "mlx-dense":
        print("memory    dense model held whole in memory (no streaming from disk): "
              f"weights {out['settings']['weights_gb']} GB + KV cache {out['settings']['kv_gb']} GB")
    for w in (pl or {}).get("warnings", ()) if not mi else ():
        print("  WARNING:", w)
    if out["settings"]:
        print("settings  " + " ".join(f"{k}={v}" for k, v in out["settings"].items()))
    if out["reason"]:
        print("  WARNING: your sizes are used although the planner finds no room:" if out["settings"] else "  PROBLEM:",
              out["reason"])
    print("\nresult    " + ("ready" if ok and a.model else "platform ready" if ok else "NOT ready (see above)"))
    return 0 if ok else 1


def cmd_pack(a):
    """Same expert file on every system (experts_pc.bin in the model directory; no torch needed)."""
    path = need_model(a)
    engine = "mlx" if platform.system() == "Darwin" else "fast"
    m = g.check_model(path, engine)
    if m["problems"]:
        raise UserError(f"{path} cannot be packed:\n  - " + "\n  - ".join(m["problems"]))
    cfg, p = m["cfg"], m["path"]
    if a.out:
        raise UserError("--out is no longer used: every system reads experts_pc.bin from the model directory")
    if not m["unpacked"] and not a.force:
        print(f"already packed: {p / 'experts_pc.bin'} (use --force to pack again)")
        return 0
    if "pockettitan.planes" in (m["unpacked"] or "") and not a.force:
        raise UserError(m["unpacked"])
    return pack_pc(p, cfg["num_hidden_layers"] * cfg["num_experts"] * g.blob_bytes(cfg))


def disk_space(dst, size):
    where = dst.absolute()
    while not where.exists():
        where = where.parent
    free = shutil.disk_usage(where).free
    if free < size + 2e9:
        raise UserError(f"not enough disk space at {where}: need {(size + 2e9) / 1e9:.1f} GB, {free / 1e9:.1f} GB free")


def in_use(path):
    """Windows: is the file open in another program, so that it cannot be replaced? (Elsewhere it always can.)"""
    if os.name != "nt" or not path.exists():
        return False
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = ctypes.c_void_p
    k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
                              ctypes.c_ulong, ctypes.c_void_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k.CreateFileW(str(path), 0x10000, 7, None, 3, 0, None)  # DELETE access, sharing everything, existing file
    if h == ctypes.c_void_p(-1).value:
        return ctypes.get_last_error() in (5, 32)  # access denied, sharing violation
    k.CloseHandle(h)
    return False


def fsync(path):
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def pack_pc(p, size):
    """Pack for the PC engine. The old pair (experts_pc.bin, .json) stays valid until the new data is safely on disk;
    from then on there is no .json, which every reader treats as "not packed", until the new pair is in place. A .json
    must never describe the other .bin: formats v1 and v2 have the same size."""
    target, js, journal = p / "experts_pc.bin", p / "experts_pc.json", p / "experts_pc.journal"
    part, pjs = p / "experts_pc_new.partial", p / "experts_pc_new.json"  # pack_pc.main names the .json after its output
    try:
        from pockettitan.pack_pc import main as pack
        from pockettitan.planes import _lock
    except ImportError as e:
        raise UserError(f"missing package: {e} (run `pockettitan doctor`)") from e
    lock = _lock(p / "experts_pc.lock")  # the format converter's lock: never two writers
    try:
        lock.__enter__()
    except RuntimeError as e:
        raise UserError(f"{e} (or it is being packed)") from None
    try:
        for f in (part, pjs, p / "experts_pc.partial"):  # left by a killed run; they count against the free space
            f.unlink(missing_ok=True)
        disk_space(p, size)
        busy = f"{target} is in use: close the program that has it open (a pockettitan run, chat or serve?)"
        if in_use(target):
            raise UserError(busy)
        print(f"packing {size / 1e9:.1f} GB into {target} ...", flush=True)
        try:
            pack(p, part)
            fsync(part)
            fsync(pjs)
            old = js.read_bytes() if js.exists() else None
            js.unlink(missing_ok=True)
            try:
                os.replace(part, target)
            except OSError:
                if old is not None:
                    js.write_bytes(old)
                raise UserError(busy) from None
            journal.unlink(missing_ok=True)  # of an unfinished conversion of the old file
            os.replace(pjs, js)
        finally:
            for f in (part, pjs):
                f.unlink(missing_ok=True)
    finally:
        lock.__exit__(None, None, None)
    return 0


def cmd_run(a):
    need_model(a)
    prompt = " ".join(a.prompt) if a.prompt else "-"
    if prompt == "-":
        if sys.stdin.isatty():
            raise UserError("give a prompt (or pipe it on standard input)")
        prompt = sys.stdin.read()
    if not prompt.strip():
        raise UserError("empty prompt")
    sess = prepare(a)
    try:
        msgs = ([dict(role="system", content=a.system)] if a.system else []) + [dict(role="user", content=prompt)]
        _, _, res = generate(sess, sess.encode(msgs, a.think), a, not a.quiet)
        if not a.quiet:
            eprint(stats_line(res))
        return 130 if res.finish_reason == "cancelled" else 0
    finally:
        sess.close()


# ---------------------------------------------------------------------------------------------- job queue ----
# GOAL v6: hand a task to the big model and get on with your day (pockettitan/jobs.py).

def cmd_job(a):
    from pockettitan import jobs as J
    d = J.jobs_dir()
    if a.action == "add":
        task = " ".join(a.task) if a.task else (sys.stdin.read() if not sys.stdin.isatty() else "")
        if not task.strip():
            raise UserError("give the task (text, or on standard input)")
        files = []
        for f in a.file or []:
            try:
                files.append(dict(name=Path(f).name, text=Path(f).read_text(encoding="utf-8", errors="replace")))
            except OSError as e:
                raise UserError(f"cannot read {f}: {e}") from None
        try:
            j = J.new(d, task, files, a.out, a.max_tokens)
        except ValueError as e:
            raise UserError(str(e)) from None
        print(f"queued {j['id']}: the answer will be written to {j['out']} (run `pockettitan job run --model ...`, "
              f"or a running `pockettitan serve` takes it)")
        return 0
    jobs = J.load_all(d, warn=eprint)
    if a.action == "list":
        if not jobs:
            print("no jobs")
        for j in jobs:
            extra = f", {j['minutes']} min" if j.get("minutes") is not None else ""
            extra += f", {j['error']}" if j.get("error") else ""
            print(f"{j['id']}  {j['status']:8s} {j['task'][:60]!r}{extra}  -> {j['out']}")
        return 0
    if not any(j["status"] in ("queued", "running") for j in jobs):  # running: maybe cut off, requeued below
        print("no queued jobs")
        return 0
    need_model(a)
    lock = J.Lock(d)
    if not lock.acquire():
        raise UserError(f"another `job run` or server is working on the queue (if not, delete {lock.p})")
    try:
        failed = False
        J.requeue_running(d)
        todo = [j for j in J.load_all(d) if j["status"] == "queued"]
        sess = prepare(a)
        try:
            def gen(prompt, max_tokens):
                msgs = ([dict(role="system", content=a.system)] if a.system else []) + [dict(role="user", content=prompt)]
                a2 = argparse.Namespace(**{**vars(a), "max_tokens": max_tokens or a.max_tokens})
                text, _, res = generate(sess, sess.encode(msgs, a.think), a2, not a.quiet)
                return text, (res.finish_reason if res is not None else "incomplete")
            for j in todo:
                j = J.load(d, j["id"])
                if not j or j["status"] != "queued":
                    continue
                eprint(f"job {j['id']}: {j['task'][:60]!r}")
                try:
                    if not J.run_one(d, j, gen):
                        return 130
                except KeyboardInterrupt:
                    return 130
                failed = failed or j["status"] == "failed"
                eprint(f"job {j['id']} {j['status']}" + (f" in {j['minutes']} min -> {j['out']}" if j["status"] == "done"
                                                          else f": {j.get('error')}"))
        finally:
            sess.close()
    finally:
        lock.release()
    return 1 if failed else 0


def cmd_mcp(a):
    from pockettitan import jobs as J
    from pockettitan import telemetry
    J.mcp_serve(J.Remote(a.url, a.api_key or os.environ.get("POCKETTITAN_API_KEY")), version=telemetry.CODE_ID)
    return 0


def cmd_chat(a):
    interactive = sys.stdin.isatty() and sys.stderr.isatty()
    if not a.model and interactive:
        local = Path.home() / "models" / "Qwen4-35B-A3B-GSQ"
        if (local / "gsq.json").is_file():
            a.model = str(local)
        else:
            raise UserError(f"No model found at {local}. Use pockettitan --model PATH "
                            "or follow docs/MAC_QUICKSTART.md to set up the model.")
    path = Path(need_model(a)).expanduser()
    a.model = str(path)
    tools = interactive and not a.offline and (path / "gsq.json").is_file()
    if not tools and (a.folder or a.anticipate or a.search_provider):
        raise UserError("Tools require an interactive Qwen4 GSQ session without --offline.")
    workspace = None
    if tools:
        from pockettitan.local_files import Workspace
        a.search_provider = a.search_provider or "bing"
        root = Path(a.folder).expanduser() if a.folder else Path(
            os.environ.get("POCKETTITAN_HOME") or Path.home() / ".pockettitan") / "files"
        if not a.folder:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
        workspace = Workspace(root)
        os.environ["POCKETTITAN_LIVE_TEXT"] = "0"
        os.environ["POCKETTITAN_PROMPT_STORE"] = "0"
    from pockettitan.chat_sessions import admission
    with admission() as allowed:
        if not allowed:
            eprint("Chat cancelled. No model loaded.")
            return 0
        sess = prepare(a)
        try:
            return chat_loop(sess, a, workspace)
        finally:
            sess.close()


def chat_loop(sess, a, workspace=None):
    """Shared chat commands and display. Verbose mode adds engine statistics."""
    st = ui.Style(sys.stderr)
    first = [dict(role="system", content=a.system)] if a.system else []
    if workspace is not None:
        from pockettitan import standalone
        standalone.markers(sess.tok)
        web = standalone.WebState()
        first = [dict(role="system", content=standalone.POLICY + ("\n" + a.system if a.system else ""))]
    used = 0
    msgs, history = list(first), None  # history: the conversation as token ids
    level = a.think  # the think level `history` was built with
    show = not (a.hide_thinking or a.quiet)
    last, before, after = None, None, None  # the last answer and the engine counters around it (/stats)
    try:
        import readline  # noqa: F401  arrows and history in input() (libedit on macOS: the prompt stays plain)
    except Exception:  # noqa: BLE001
        pass
    t0, m = getattr(prepare, "t0", None), ui.mem_gb()
    eprint(st.row("ready", " · ".join(x for x in (f"in {time.perf_counter() - t0:.0f} s" if t0 else None,
                                                   f"uses {m:.1f} GB of memory" if m else None,
                                                   "/help for commands") if x)))
    if workspace is not None:
        eprint(st.row("tools", standalone.safe(str(workspace.root)) + " · file approval required", cut=False))
        eprint(st.row("web", f"automatic search ({a.search_provider}) and HTTPS fetch", cut=False))
    elif a.offline:
        eprint(st.row("offline", "Web and file tools disabled"))
    eprint(st.row("thinking", "off" if a.think == "off" else a.think + (" · shown" if show else " · hidden")))
    eprint(st.row("commands", ui.COMMANDS if st.width() >= 55 else "/help · /exit"))
    eprint(st.rule())
    warm = workspace is not None and a.anticipate
    armed = False  # Ctrl+C pressed once at the prompt: a second press quits
    while True:
        try:
            prompt = st.section("You") + " "
            if warm:
                warm = False
                line = ui.read_message(prompt, lambda: standalone.prime(sess, first, think_of(a))).strip()
            else:
                line = ui.read_message(prompt).strip()
            armed = False
        except EOFError:
            eprint()
            return 0
        except KeyboardInterrupt:
            if armed:
                eprint()
                return 0
            armed = True
            eprint("\n" + st.dim("  (Ctrl+C again to quit · /exit)"))
            continue
        if not line:
            continue
        cmd = line.split()
        if cmd[0] in ("/exit", "/quit"):
            return 0
        if cmd[0] in ("/new", "/reset"):
            msgs, history = list(first), None
            if workspace is not None:
                web = standalone.WebState()
            last, before, after, used = None, None, None, 0
            eprint(st.row("new chat", "the conversation starts again"))
            continue
        if cmd[0] == "/stats":
            eprint(ui.stats(sess, st, last, before, after, used))
            continue
        if cmd[0] in ("/help", "/?"):
            eprint(ui.help_text(st))
            continue
        if cmd[0] == "/thinking":
            arg = cmd[1] if len(cmd) == 2 else None
            if arg in ("show", "hide"):
                show = arg == "show"
                if show and a.think == "off":
                    a.think = "low"
                eprint(st.row("thinking", a.think + (" · shown" if show else " · hidden (only how long)")))
            elif arg in ("on", "off") or arg in g.THINK_LEVELS:
                a.think = {"on": "low"}.get(arg, arg)
                eprint(st.row("thinking", a.think
                              + (" · the chat is read again on your next message" if history else "")))
            else:
                eprint(st.row("thinking", f"is {a.think} · {'shown' if show else 'hidden'} · /help for commands"))
            continue
        if line.startswith("/"):
            eprint(st.row("unknown", f"{cmd[0]} · /help lists the commands"))
            continue
        if workspace is not None:
            trial = msgs + [dict(role="user", content=line)]
            try:
                res, history_ids, start, end = standalone.turn(
                    sess, trial, workspace, think_of(a), sampling(a, sess.defaults),
                    a.max_tokens, provider=a.search_provider, style=st, show=show, quiet=a.quiet,
                    history=history if level == a.think else None, web=web)
            except EOFError:
                return 0
            except KeyboardInterrupt:
                eprint("\nInterrupted. Completed actions are retained.")
                continue
            except (UserError, ValueError, OSError, RuntimeError) as exc:
                eprint(ui.error(st, standalone.safe(str(exc))))
                continue
            finally:
                # A completed tool action survives cancellation of its follow-up answer.
                if trial[-1]["role"] == "tool":
                    msgs, history = trial, None
                    last, before, after, used = None, None, None, len(getattr(sess, "fed", []))
            history, level = history_ids, a.think
            msgs, last, used, before, after = trial, res, len(history), start, end
            if not a.quiet:
                eprint(st.summary(ui.footer(sess, res, used)))
                if a.verbose:
                    eprint(stats_line(res))
            continue
        msgs.append(dict(role="user", content=line))
        swap0 = ui.swap_io()
        try:
            if history and sess.think_kwargs(level) != sess.think_kwargs(a.think):
                history = None  # the level sits in the prompt's header: the prompt is rebuilt (and re-read)
            ids = sess.next_turn(history, line, a.think) if history else None
            if ids:
                try:
                    sess.room(len(ids), a.max_tokens)
                except g.ContextOverflow:
                    ids = None  # the kept thinking fills the context: rebuild from the messages (the template trims it)
            ids = ids or sess.encode(msgs, a.think)
            level = a.think
            before = ui.counters(sess)
            text, thought, res = ui.generate(sess, ids, a, st, sampling(a, sess.defaults), think_of(a), show)
            after, last = ui.counters(sess), res
        except UserError as e:
            msgs.pop()
            eprint(ui.error(st, f"{e} · /new or /reset starts a new chat"))
            continue
        except KeyboardInterrupt:  # the third Ctrl+C during an answer
            eprint()
            return 130
        except Exception as e:  # noqa: BLE001  the session resets the engine before the next answer
            msgs.pop()
            debug()
            eprint(f"error: {g.brief(e)}" if a.verbose else ui.error(st, f"{g.brief(e)} · the question was dropped, ask again or /new"))
            continue
        if text or thought:
            msgs.append(dict(role="assistant", content=text, **({"reasoning_content": thought} if thought else {})))
            history = ids + res.ids
            if sess.think_ids and res.reasoning_tokens and res.reasoning_s is None:
                history = None  # stopped inside the thinking: the next prompt is rebuilt from the messages
        else:
            msgs.pop()
        used = len(history) if history else len(ids) + len(res.ids)
        if not a.quiet:
            try:
                warn = ui.warnings(sess, used, swap0, ui.swap_io(), getattr(ui.generate, "swap_said", False))
            except KeyboardInterrupt:  # one more Ctrl+C just after the answer stopped: no reason to quit
                warn = []
            for w in warn:
                eprint(ui.warn_line(st, w))
            eprint(st.summary(ui.footer(sess, res, used)))
            if a.verbose:
                eprint(stats_line(res))


# --------------------------------------------------------------------------------------------------- server ----
JOB_MAX_TOKENS = 2048  # a delegated task's answer, unless the task says otherwise
MAX_BODY = 32 << 20  # agents send long conversations (Claude Code: several MB)
DASHBOARD = Path(__file__).with_name("dashboard.html")
DASHBOARD_DEV = Path(__file__).with_name("dashboard_dev.html")  # the developer view, at /dev
MAX_WAITING = 8
KEEPALIVE_S = 10
MAP_S = 300  # the expert map and the trend charts show the last 5 minutes


class HTTPError(Exception):
    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status, self.code = status, code


class Disconnected(Exception):
    """The client went away."""


class EngineError(Exception):
    """Generation failed (wraps the engine's exception, so that its OSErrors are not taken for socket errors)."""


def _num(d, key, lo, hi, integer=False):
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int if integer else (int, float)) or not lo <= v <= hi:
        raise HTTPError(400, f"{key} must be {'an integer' if integer else 'a number'} between {lo} and {hi}")
    return v


def _bool(v, name):
    if v is not None and not isinstance(v, bool):
        raise HTTPError(400, f"{name} must be true or false")
    return bool(v)


def _content(c):
    if isinstance(c, list):  # OpenAI content parts; images and files: a placeholder (this server reads text only)
        if not all(isinstance(p, dict) and isinstance(p.get("type"), str) for p in c):
            raise HTTPError(400, "content parts must be objects with a type")
        c = "".join(p.get("text") or "" if p["type"] == "text" else agentapi.OMITTED for p in c)
    if not isinstance(c, str):
        raise HTTPError(400, "message content must be a string")
    try:
        c.encode("utf-8")
    except UnicodeEncodeError:
        raise HTTPError(400, "message content is not valid Unicode") from None
    return c


# OpenAI's reasoning_effort words (and a few other clients' names) -> our levels
EFFORT = {"none": "off", "off": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max",
          "model": "model"}


def parse_think(d, default=None):
    """Thinking settings of a request: reasoning_effort (OpenAI), chat_template_kwargs.enable_thinking (vLLM, SGLang),
    think (Ollama), reasoning_budget_tokens or thinking_budget / thinking_budget_tokens / thinking_token_budget (as
    Strata, llama.cpp, vLLM and Qwen name it), reasoning_time_s (ours). Anything missing comes from the server's options."""
    default = default or g.Think()
    level, budget, secs = default.level, default.budget, default.seconds
    eff = d.get("reasoning_effort")
    if eff is None and isinstance(d.get("reasoning"), dict):
        eff = d["reasoning"].get("effort")
    if eff is not None:
        if not isinstance(eff, str) or eff.lower() not in EFFORT:
            raise HTTPError(400, "reasoning_effort must be one of " + ", ".join(EFFORT))
        level = EFFORT[eff.lower()]
    kw = d.get("chat_template_kwargs")
    if kw is not None and not isinstance(kw, dict):
        raise HTTPError(400, "chat_template_kwargs must be an object")
    ke = (kw or {}).get("reasoning_effort")
    if eff is None and ke is not None:
        if not isinstance(ke, str) or ke.lower() not in EFFORT:
            raise HTTPError(400, "chat_template_kwargs.reasoning_effort must be one of " + ", ".join(EFFORT))
        level = EFFORT[ke.lower()]
    for name, v in (("enable_thinking", (kw or {}).get("enable_thinking")), ("think", d.get("think"))):
        if isinstance(v, str) and name == "think":  # Ollama: think: "low" | "medium" | "high"
            if v.lower() not in EFFORT:
                raise HTTPError(400, "think must be true, false or one of " + ", ".join(EFFORT))
            level = EFFORT[v.lower()]
        elif v is not None:
            if _bool(v, name):
                level = level if level != "off" else "model"
            else:
                level = "off"
    r = d.get("reasoning") if isinstance(d.get("reasoning"), dict) else {}
    for k, src in (("reasoning_budget_tokens", d), ("thinking_budget", d), ("thinking_budget_tokens", d),
                   ("thinking_token_budget", d), ("max_tokens", r)):
        v = src.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not -1 <= v <= 1 << 30:
            raise HTTPError(400, f"{k} must be a whole number of tokens (0 or -1: no limit)")
        budget = int(v) if v > 0 else None
        break
    v = _num(d, "reasoning_time_s", 0, 1e7)
    if v is not None:
        secs = v or None
    return g.Think(level, budget, secs)


def parse_chat(d, model_id, defaults, think_default=None):
    """Validate a /v1/chat/completions body -> dict(messages, max_tokens, sampling, stop, stream, usage)."""
    if not isinstance(d, dict):
        raise HTTPError(400, "the body must be a JSON object")
    # one model per server: any model name is this model (clients insist on their own names)
    for k in ("logprobs", "top_logprobs", "logit_bias"):
        if d.get(k):
            raise HTTPError(400, f"{k} is not supported")
    if _num(d, "n", 1, 1 << 30, True) not in (None, 1):
        raise HTTPError(400, "only n = 1 is supported")
    try:
        tools, schemas, choice = agentapi.openai_tools(d)
    except agentapi.RequestError as e:
        raise HTTPError(400, str(e)) from None
    rf = d.get("response_format")
    if rf not in (None, {"type": "text"}) and (not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema")):
        raise HTTPError(400, "response_format: text, json_object or json_schema")
    ms = d.get("messages")
    if not isinstance(ms, list) or not ms:
        raise HTTPError(400, "messages must be a non-empty list")
    messages = []
    for m in ms:
        role = m.get("role") if isinstance(m, dict) else None
        role = {"developer": "system", "function": "tool"}.get(role, role)
        if role not in ("system", "user", "assistant", "tool"):
            raise HTTPError(400, "each message needs a role: system, user, assistant or tool")
        c = m.get("content")
        msg = dict(role=role, content="" if c is None and role in ("assistant", "tool") else _content(c))
        if role == "assistant" and m.get("tool_calls"):
            try:
                msg["tool_calls"] = agentapi.assistant_calls(m["tool_calls"])
            except agentapi.RequestError as e:
                raise HTTPError(400, str(e)) from None
        if role == "tool":
            msg["tool_call_id"] = m.get("tool_call_id") or ""
            if m.get("name"):
                msg["name"] = m["name"]
        rc = m.get("reasoning_content")
        if role == "assistant" and isinstance(rc, str) and rc:
            msg["reasoning_content"] = rc  # the chat template decides whether earlier thinking is kept
        messages.append(msg)
    messages = agentapi.late_system_to_user(messages)
    if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"):  # asked, not enforced
        sch = (rf.get("json_schema") or {}).get("schema")
        last = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] in ("user", "tool")), None)
        if last is None:
            raise HTTPError(400, "response_format json needs a user message")
        messages[last] = dict(messages[last], content=messages[last]["content"] + "\n\nAnswer with one JSON object only"
                              + (" matching this JSON schema: " + json.dumps(sch) if sch else "") + ".")
    n = [_num(d, k, 1, 1 << 30, True) for k in ("max_completion_tokens", "max_tokens")]
    stop = d.get("stop")
    stop = [] if stop is None else [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(s, str) and 0 < len(s) <= 256 for s in stop):
        raise HTTPError(400, "stop must be a string or a list of at most 4 non-empty strings (256 characters)")
    sm = dict(temperature=_num(d, "temperature", 0, 2), top_p=_num(d, "top_p", 0, 1),
              top_k=_num(d, "top_k", 0, 1 << 30, True), seed=_num(d, "seed", -(1 << 63), (1 << 64) - 1, True))
    so = d.get("stream_options")
    if so is not None and not isinstance(so, dict):
        raise HTTPError(400, "stream_options must be an object")
    return dict(messages=messages, tools=tools, schemas=schemas, tool_choice=choice,
                max_tokens=n[0] or n[1], stop=stop, stream=_bool(d.get("stream"), "stream"),
                think=parse_think(d, think_default),
                usage=_bool((so or {}).get("include_usage"), "include_usage"),
                sampling=dataclasses.replace(defaults, **{k: v for k, v in sm.items() if v is not None})
                if any(v is not None for v in sm.values()) else defaults)


class Service:
    """The session, plus: a lock (one generation at a time), and one worker thread that makes every engine call (the
    CPU kernel's OpenMP team belongs to the calling thread; HTTP threads come and go)."""

    def __init__(self, load, budget_gb=None):
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="engine")
        self.lock, self.tok_lock, self.count_lock = threading.Lock(), threading.Lock(), threading.Lock()
        self.active, self.stopping, self.created = 0, False, int(time.time())
        self.sess = self.worker.submit(load).result()
        # dashboard: what the engine is doing, the last answers, the last engine snapshot
        self.live = dict(phase="idle", prompt_tokens=0, prefilled=0, since=time.time())
        self.history, self.snap, self.budget_gb, self.gpu, self.job = [], None, budget_gb, None, None
        self.uses = []  # (time, copy of the engine's use counts): the expert map shows the last MAP_S seconds
        self.last_map, self.conv = None, None  # the last expert map; the last conversation (for prompt reuse)
        from pockettitan.monitor import engine_snapshot  # first snapshot now: the page has the layout before any answer
        self.snap = self.worker.submit(engine_snapshot, self.sess.eng).result()
        if hasattr(self.sess.eng, "uses"):
            self.uses = [(time.time(), self.worker.submit(lambda: dict(self.sess.eng.uses)).result())]

    @contextlib.contextmanager
    def place(self):
        """A place in the queue (503 when it is full)."""
        with self.count_lock:
            if self.active > MAX_WAITING:
                raise HTTPError(503, "too many requests waiting")
            self.active += 1
        try:
            yield
        finally:
            with self.count_lock:
                self.active -= 1

    def events(self, ids, req, idle):
        """Wait for our turn, then yield the session's events. idle() is called while waiting; it and the consumer may
        raise to give up: the generation is then closed before the lock is released."""
        while not self.lock.acquire(timeout=KEEPALIVE_S):
            idle()
        gen, end = None, object()
        try:
            gen = self.sess.stream(ids, req["max_tokens"], req["sampling"], req["stop"], cancel=lambda: self.stopping,
                                   think=req.get("think"))
            self.conv, text = None, []
            self.live = dict(phase="prefill", prompt_tokens=len(ids), prefilled=0, since=time.time(), written=0,
                             thought=0, started=time.time(), think=(req.get("think") or g.Think()).level)
            while True:
                try:
                    ev = self.worker.submit(next, gen, end).result()
                except Exception as e:  # noqa: BLE001
                    raise EngineError(f"{type(e).__name__}: {e}") from e
                if ev is end:
                    return
                self._note(ev)
                if ev[0] == "text":
                    text.append(ev[1])
                elif ev[0] == "done" and ev[1].finish_reason == "stop" and not (ev[1].reasoning_tokens and ev[1].reasoning_s is None):
                    self.conv = None if req.get("tools") else dict(messages=req["messages"], level=(req.get("think") or g.Think()).level,
                                     text="".join(text), ids=ids + ev[1].ids)
                yield ev
        finally:
            self.live = dict(self.live, phase="idle", since=time.time())
            pub = getattr(self.sess.eng, "_live", None)
            if pub:  # tell `pockettitan monitor` at once that the answer is over
                self._publish()
                self.worker.submit(pub.tick, True)
            try:
                if gen is not None:
                    self.worker.submit(gen.close).result()
            finally:
                self.lock.release()

    def _note(self, ev):
        try:
            self._note_state(ev)
        finally:
            self._publish()

    def _note_state(self, ev):
        kind, v = ev
        if kind == "prefill":
            self.live = dict(self.live, prefilled=v[0])
        elif kind == "reasoning":  # pieces of thinking: the phase, and a speed estimate for engines without counters
            ph = dict(phase="thinking", since=time.time()) if self.live["phase"] != "thinking" else {}
            self.live = dict(self.live, thought=self.live.get("thought", 0) + 1, **ph)
        elif kind == "text":  # text pieces: a speed estimate for engines without counters (Mac)
            ph = dict(phase="decode", since=time.time()) if self.live["phase"] != "decode" else {}
            self.live = dict(self.live, written=self.live.get("written", 0) + 1, **ph)
        elif kind == "done":
            self.history = (self.history + [dict(at=time.time(), prompt_tokens=v.prompt_tokens, reused=v.reused_tokens,
                                                 tokens=v.completion_tokens, ttft_s=round(v.ttft_s, 2),
                                                 tok_s=round(v.tok_s, 2), finish=v.finish_reason,
                                                 thinking=v.reasoning_tokens, think_cut=v.think_cut,
                                                 think_s=None if v.reasoning_s is None else round(v.reasoning_s, 2),
                                                 total_s=round(time.time() - self.live.get("started", time.time()), 2))])[-20:]

    def stats(self, with_map=False):
        """The dashboard's numbers. The engine part is read on the engine's thread, between two tokens; if that
        takes longer than a moment (a long prompt chunk), the previous engine snapshot is returned."""
        from pockettitan import monitor as mo
        eng = self.sess.eng
        emap = None
        if self.job is not None and self.job.done():  # a snapshot that came late: keep it
            try:
                self.snap, m = self.job.result()
                self.last_map = m or self.last_map
            except Exception:  # noqa: BLE001
                pass
            self.job = None
        pub = getattr(eng, "_live", None)  # the engine's telemetry already builds the map every 10 s (numpy)
        own_map = with_map and not (pub and hasattr(eng, "uses"))
        if self.job is None:  # never more than one snapshot waiting for the engine
            self.job = self.worker.submit(lambda: (mo.engine_snapshot(eng), self._map(eng) if own_map else None))
            try:
                self.snap, m = self.job.result(timeout=0.5)
                self.last_map = m or self.last_map
                self.job = None
            except Exception:  # noqa: BLE001  (timeout: the engine is busy; the previous snapshot is shown)
                pass
        emap = self.last_map if own_map else (pub.map if with_map and pub else None)
        map_at = pub.map_at if pub and not own_map else None
        if self.gpu is None:
            self.gpu = mo.GpuProbe()
        return dict(model=self.sess.model_id, now=time.time(), started=self.created, live=self.live,
                    history=self.history, engine=self.snap, map=emap, map_at=map_at, budget_gb=self.budget_gb,
                    text=getattr(getattr(eng, "e", eng), "live_text", None),
                    process=mo.process_memory(), system=mo.system_memory(), gpu=mo.gpu_memory() | self.gpu.get(),
                    queue=self.active, platform=mo.platform_info())

    def _publish(self):
        """Our phase and answers go into the engine's live file, so `pockettitan monitor` shows them too."""
        pub = getattr(self.sess.eng, "_live", None)
        if pub:
            pub.extra = dict(live=self.live, history=self.history, budget_gb=self.budget_gb)

    def tool_format(self):
        """How the model spells a tool call (json or xml), from its chat template."""
        if not hasattr(self, "_tool_fmt"):
            self._tool_fmt = agentapi.tool_format(getattr(self.sess.tok, "chat_template", ""))
        return self._tool_fmt

    def follow_up(self, req):
        """Prompt ids that continue the last conversation without re-encoding it, when this request is that
        conversation plus our answer (same text) plus one user message, at the same think level; else None. Clients
        do not send the thinking back, and re-encoding would differ from what the engine holds from the first
        thinking token on, so the whole prompt would be read again."""
        c, m = self.conv, req["messages"]
        if (not c or len(m) != len(c["messages"]) + 2 or m[:-2] != c["messages"] or c["level"] != req["think"].level
                or m[-2]["role"] != "assistant" or m[-2]["content"].strip() != c["text"].strip() or m[-1]["role"] != "user"):
            return None
        return self.sess.next_turn(c["ids"], m[-1]["content"], c["level"])

    def _map(self, eng):
        """The expert map over the last MAP_S seconds (engine thread)."""
        from pockettitan import monitor as mo
        if not hasattr(eng, "uses"):
            return mo.expert_map(eng)
        now = time.time()
        cur = eng.uses
        if self.uses and any(cur.get(k, 0) < v for k, v in list(self.uses[-1][1].items())[:64]):
            self.uses = []  # the counts went back (engine reset): start the window again
        if not self.uses or now - self.uses[-1][0] >= 10:  # one copy per 10 s at most (memory)
            self.uses.append((now, dict(cur)))
        while len(self.uses) > 1 and self.uses[1][0] <= now - MAP_S:  # keep one copy at least MAP_S old
            self.uses.pop(0)
        t0, base = self.uses[0]
        m = mo.expert_map(eng, base)
        return m and dict(m, window_s=round(now - t0))

    def run_job(self, prompt, max_tokens=None):
        """One delegated task (pockettitan/jobs.py), through the same lock as the chat requests."""
        req = parse_chat({"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens or JOB_MAX_TOKENS},
                         self.sess.model_id, self.sess.defaults, getattr(self.sess, "think_default", None))
        with self.tok_lock:
            ids = self.sess.encode(req["messages"], req["think"].level)
        self.sess.room(len(ids), req["max_tokens"])
        text, res, conv = [], None, self.conv

        class Stop(Exception):
            pass

        def idle():  # waiting behind a chat: give up when the server is stopping
            if self.stopping:
                raise Stop
        try:
            with contextlib.closing(self.events(ids, req, idle)) as evs:
                for kind, v in evs:
                    if kind == "text":
                        text.append(v)
                    elif kind == "done":
                        res = v
        except Stop:
            return "", "cancelled"
        finally:
            self.conv = conv  # a task must not replace the chat's reusable prompt
        return "".join(text), (res.finish_reason if res is not None else "incomplete")

    def close(self):
        self.stopping = True  # a running generation ends after its current token
        if self.lock.acquire(timeout=60):
            self.worker.submit(self.sess.close).result()
            self.worker.shutdown(wait=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "pockettitan", ""
    timeout = 30
    body_read = False

    @property
    def svc(self):
        return self.server.service

    def log_message(self, fmt, *a):
        if not self.server.quiet:
            super().log_message(fmt, *a)

    def _head(self, status, ctype, length=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")  # also sets close_connection
        self.end_headers()

    def _file(self, path, ctype):
        b = path.read_bytes()
        try:
            self._head(200, ctype, len(b))
            if self.command != "HEAD":
                self.wfile.write(b)
        except OSError:
            self.close_connection = True

    def _json(self, status, obj):
        b = json.dumps(obj).encode()
        try:
            self._head(status, "application/json", len(b))
            if self.command != "HEAD":
                self.wfile.write(b)
            if self.command == "POST" and not self.body_read:
                # closing with unread input resets the connection, and the client may lose the answer
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(1)
                for _ in range(64):
                    if not self.connection.recv(65536):
                        break
        except OSError:
            self.close_connection = True

    @staticmethod
    def _err(status, message, code=None):
        return {"error": {"message": message, "type": "server_error" if status >= 500 else "invalid_request_error",
                          "param": None, "code": code}}

    def send_error(self, code, message=None, explain=None):  # the base class's own errors (bad request line, ...)
        self._json(code, self._err(code, message or "error"))

    def _route(self, fn):
        try:
            if not self.server.host_ok(self.headers.get("Host", "localhost")):
                raise HTTPError(403, "unexpected Host header")
            if not self.server.key_ok(self.path, self.headers):
                raise HTTPError(401, "missing or wrong API key (send it as 'Authorization: Bearer <key>' or 'x-api-key')")
            fn(self.path.split("?", 1)[0])
        except HTTPError as e:
            if self.path.startswith("/v1/messages"):
                kind = {404: "not_found_error", 413: "request_too_large", 503: "overloaded_error"}.get(
                    e.status, "api_error" if e.status >= 500 else "invalid_request_error")
                return self._json(e.status, {"type": "error", "error": {"type": kind, "message": str(e)}})
            self._json(e.status, self._err(e.status, str(e), e.code))
        except (Disconnected, OSError):
            self.close_connection = True
        except Exception as e:  # noqa: BLE001
            eprint(f"internal error: {type(e).__name__}: {e}")
            if self.path.startswith("/v1/messages"):
                return self._json(500, {"type": "error", "error": {"type": "api_error",
                                                                   "message": "generation failed; see the server log"}})
            self._json(500, self._err(500, "generation failed; see the server log"))

    def do_GET(self):
        self._route(self._get)

    def do_POST(self):
        self._route(self._post)

    def _get(self, path):
        if path == "/health":  # the monitor also says which code it runs: an engine with newer code replaces it
            from pockettitan import telemetry
            mon = not hasattr(self.svc, "sess")
            return self._json(200, {"status": "ok", "monitor": mon, **({"code": telemetry.CODE_ID} if mon else {})})
        if path in ("/", "/dashboard"):
            return self._file(DASHBOARD, "text/html; charset=utf-8")
        if path in ("/dev", "/dev/"):
            return self._file(DASHBOARD_DEV, "text/html; charset=utf-8")
        if path == "/stats":
            st = self.svc.stats(with_map="map=1" in self.path.split("?", 1)[-1])
            if not self.server.local_only:  # other machines may see the numbers, not the prompts and answers
                st = dict(st, text=None)
            from pockettitan.telemetry import CODE_ID  # the page reloads itself when this changes
            return self._json(200, dict(st, code=CODE_ID))
        if not hasattr(self.svc, "sess"):  # `pockettitan monitor`: the dashboard only
            raise HTTPError(404, "this is the monitor; the model's API is served by `pockettitan serve`")
        if path in ("/v1/chat/completions", "/v1/responses"):
            raise HTTPError(405, "use POST")
        if path == "/v1/jobs" or path.startswith("/v1/jobs/"):
            from pockettitan import jobs as J
            d = J.jobs_dir()
            if path == "/v1/jobs":
                return self._json(200, {"object": "list", "data": [J.public(j) for j in J.load_all(d)[-J.LIST_LIMIT:]]})
            j = J.load(d, path[len("/v1/jobs/"):])
            if j is None:
                raise HTTPError(404, "no such task")
            return self._json(200, J.public(j, with_answer=True))
        if path != "/v1/models":
            raise HTTPError(404, "not found")
        self._json(200, {"object": "list", "data": [{"id": self.svc.sess.model_id, "object": "model",
                                                     "created": self.svc.created, "owned_by": "local"}]})

    def _body(self):
        ct = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ct != "application/json":  # also stops cross-site form posts from a browser
            raise HTTPError(415, "Content-Type must be application/json")
        cl = self.headers.get("Content-Length", "")
        if self.headers.get("Transfer-Encoding") or not cl:
            raise HTTPError(411, "Content-Length is required")
        if not (cl.isascii() and cl.isdigit()):
            raise HTTPError(400, "bad Content-Length")
        if len(cl) > 12 or int(cl) > MAX_BODY:
            raise HTTPError(413, f"body larger than {MAX_BODY} bytes")
        raw = self.rfile.read(int(cl))
        self.body_read = True
        if len(raw) != int(cl):
            raise Disconnected
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            raise HTTPError(400, "the body is not valid JSON") from None

    def _post(self, path):
        if not hasattr(self.svc, "sess") and path == "/monitor/quit" and self.headers.get("X-PocketTitan") == "quit":
            # an engine with newer code takes over the port
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return self._json(200, {"status": "quitting"})
        if not hasattr(self.svc, "sess"):  # `pockettitan monitor`
            raise HTTPError(404, "this is the monitor; the model's API is served by `pockettitan serve`")
        if path == "/v1/models":
            raise HTTPError(405, "use GET")
        if path == "/v1/jobs":
            from pockettitan import jobs as J
            body = self._body()
            task, files = body.get("task") if isinstance(body, dict) else None, (body or {}).get("files") or []
            if not isinstance(task, str) or not task.strip():
                raise HTTPError(400, "task (a non-empty string) is required")
            if not (isinstance(files, list) and all(isinstance(f, dict) and isinstance(f.get("name"), str)
                                                    and isinstance(f.get("text"), str) for f in files)):
                raise HTTPError(400, "files must be a list of {name, text}")
            if sum(len(f["text"]) for f in files) > J.MAX_JOB_CHARS:
                raise HTTPError(413, f"the files are larger than {J.MAX_JOB_CHARS} characters")
            mt = body.get("max_tokens")
            if mt is not None and not (isinstance(mt, int) and not isinstance(mt, bool) and 0 < mt <= 1 << 20):
                raise HTTPError(400, "max_tokens must be a positive integer")
            j = J.new(J.jobs_dir(), task, [dict(name=Path(f["name"]).name, text=f["text"]) for f in files],
                      max_tokens=mt, source="api")
            return self._json(200, J.public(j))
        if path not in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses"):
            raise HTTPError(404, "not found")
        svc, body, meta = self.svc, self._body(), None
        anthropic = path.startswith("/v1/messages")
        try:
            if anthropic:
                body = agentapi.anthropic_to_openai(body, need_max=path == "/v1/messages")
            elif path == "/v1/responses":
                body, meta = agentapi.responses_to_openai(body)
        except agentapi.RequestError as e:
            raise HTTPError(400, str(e)) from None
        req = parse_chat(body, svc.sess.model_id, svc.sess.defaults, getattr(svc.sess, "think_default", None))
        try:
            with svc.tok_lock:
                ids = None if req["tools"] else svc.follow_up(req)
                ids = ids or svc.sess.encode(req["messages"], req["think"].level, tools=req["tools"])
                req["forced"] = ""
                if req["tool_choice"] and not svc.sess.thinks(ids):  # the answer must start with a call
                    req["forced"] = agentapi.forced_prefix(req["tool_choice"], svc.tool_format())
                    ids = ids + svc.sess.tok.encode(req["forced"], add_special_tokens=False)
            if path == "/v1/messages/count_tokens":
                return self._json(200, {"input_tokens": len(ids)})
            svc.sess.room(len(ids), req["max_tokens"])
        except g.ContextOverflow as e:
            raise HTTPError(400, str(e), "context_length_exceeded") from None
        except UserError as e:
            raise HTTPError(400, str(e)) from None
        with svc.place():
            if anthropic:
                (self._a_stream if req["stream"] else self._a_whole)(ids, req)
            elif meta is not None:
                (self._r_stream if req["stream"] else self._r_whole)(ids, req, meta)
            else:
                (self._stream if req["stream"] else self._whole)(ids, req)

    def _turn(self, ids, req, idle):
        """The session's events, with tool calls read out of the text: ("prefill", _), ("reasoning", str),
        ("text", str), ("call", dict(id, name, arguments)), then ("done", Result, finish_reason)."""
        ts = agentapi.ToolStream(req["schemas"], req.get("forced", "")) if req["tools"] else None
        with contextlib.closing(self.svc.events(ids, req, idle)) as evs:
            for kind, v in evs:
                if kind == "text" and ts:
                    yield from ts.feed(v)
                elif kind == "done":
                    if ts:
                        yield from ts.finish()
                    reason = self._finish(v)
                    yield "done", v, ("tool_calls" if ts and ts.calls and reason == "stop" else reason)
                else:
                    yield kind, v

    @staticmethod
    def _usage(r):
        return {"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                "total_tokens": r.prompt_tokens + r.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": r.reused_tokens},
                "completion_tokens_details": {"reasoning_tokens": r.reasoning_tokens}}

    @staticmethod
    def _finish(r):
        if r.finish_reason == "cancelled":
            raise HTTPError(503, "the server is shutting down")
        return r.finish_reason

    def _check_client(self):
        if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
            raise Disconnected

    @staticmethod
    def _oa_call(c, index=None):
        out = {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
        return out if index is None else {"index": index, **out}

    def _whole(self, ids, req):
        text, thought, calls, res, reason = [], [], [], None, None
        for ev in self._turn(ids, req, self._check_client):
            self._check_client()
            if ev[0] == "text":
                text.append(ev[1])
            elif ev[0] == "reasoning":
                thought.append(ev[1])
            elif ev[0] == "call":
                calls.append(self._oa_call(ev[1]))
            elif ev[0] == "done":
                res, reason = ev[1], ev[2]
        msg = {"role": "assistant", "content": "".join(text) or (None if calls else "")}
        if thought:  # the field DeepSeek, vLLM, SGLang, llama.cpp and Strata use
            msg["reasoning_content"] = "".join(thought)
        if calls:
            msg["tool_calls"] = calls
        self._json(200, {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()),
                         "model": self.svc.sess.model_id, "usage": self._usage(res),
                         "choices": [{"index": 0, "message": msg, "logprobs": None, "finish_reason": reason}]})

    def _stream(self, ids, req):
        base = {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion.chunk", "created": int(time.time()),
                "model": self.svc.sess.model_id}

        def send(obj):
            self._check_client()
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")

        def chunk(delta, reason=None):
            send({**base, "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": reason}],
                  **({"usage": None} if req["usage"] else {})})

        def alive():  # SSE comment: clients ignore it, timeouts see traffic, a closed socket raises
            self._check_client()
            self.wfile.write(b": waiting\n\n")

        self._head(200, "text/event-stream; charset=utf-8")
        try:
            chunk({"role": "assistant", "content": ""})
            n = 0
            for ev in self._turn(ids, req, alive):
                if ev[0] == "prefill":
                    alive()
                elif ev[0] == "text":
                    chunk({"content": ev[1]})
                elif ev[0] == "reasoning":
                    chunk({"reasoning_content": ev[1]})
                elif ev[0] == "call":
                    chunk({"tool_calls": [self._oa_call(ev[1], n)]})
                    n += 1
                else:
                    chunk({}, ev[2])
                    if req["usage"]:
                        send({**base, "choices": [], "usage": self._usage(ev[1])})
            self.wfile.write(b"data: [DONE]\n\n")
        except (HTTPError, EngineError) as e:  # the headers are gone: the error goes into the stream
            if isinstance(e, EngineError):
                eprint("generation failed:", e)
            send(self._err(500, str(e) if isinstance(e, HTTPError) else "generation failed; see the server log"))

    # Anthropic Messages API (Claude Code and other Anthropic clients)
    def _a_message(self, ids):
        return {"id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant",
                "model": self.svc.sess.model_id, "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": len(ids), "output_tokens": 0}}

    @staticmethod
    def _a_usage(r):
        return {"input_tokens": r.prompt_tokens - r.reused_tokens, "cache_read_input_tokens": r.reused_tokens,
                "cache_creation_input_tokens": 0, "output_tokens": r.completion_tokens}

    def _a_whole(self, ids, req):
        msg, blocks = self._a_message(ids), []
        for ev in self._turn(ids, req, self._check_client):
            self._check_client()
            k = ev[0]
            if k in ("text", "reasoning"):
                t, f = ("text", "text") if k == "text" else ("thinking", "thinking")
                if not blocks or blocks[-1]["type"] != t:
                    blocks.append({"type": t, f: ""} | ({"signature": ""} if t == "thinking" else {}))
                blocks[-1][f] += ev[1]
            elif k == "call":
                blocks.append({"type": "tool_use", "id": "toolu_" + ev[1]["id"][5:], "name": ev[1]["name"],
                               "input": json.loads(ev[1]["arguments"])})
            elif k == "done":
                msg.update(stop_reason=agentapi.anthropic_stop(ev[2]), usage=self._a_usage(ev[1]))
        msg["content"] = blocks
        self._json(200, msg)

    def _a_stream(self, ids, req):
        def send(event, obj):
            self._check_client()
            self.wfile.write(f"event: {event}\ndata: ".encode() + json.dumps(obj).encode() + b"\n\n")

        def alive():
            send("ping", {"type": "ping"})

        state = {"i": -1, "open": None}

        def close():
            if state["open"]:
                send("content_block_stop", {"type": "content_block_stop", "index": state["i"]})
                state["open"] = None

        def start(block):
            close()
            state["i"] += 1
            state["open"] = block["type"]
            send("content_block_start", {"type": "content_block_start", "index": state["i"], "content_block": block})

        self._head(200, "text/event-stream; charset=utf-8")
        try:
            send("message_start", {"type": "message_start", "message": self._a_message(ids)})
            for ev in self._turn(ids, req, alive):
                k = ev[0]
                if k == "prefill":
                    alive()
                elif k == "text":
                    if state["open"] != "text":
                        start({"type": "text", "text": ""})
                    send("content_block_delta", {"type": "content_block_delta", "index": state["i"],
                                                 "delta": {"type": "text_delta", "text": ev[1]}})
                elif k == "reasoning":
                    if state["open"] != "thinking":
                        start({"type": "thinking", "thinking": "", "signature": ""})
                    send("content_block_delta", {"type": "content_block_delta", "index": state["i"],
                                                 "delta": {"type": "thinking_delta", "thinking": ev[1]}})
                elif k == "call":
                    start({"type": "tool_use", "id": "toolu_" + ev[1]["id"][5:], "name": ev[1]["name"], "input": {}})
                    send("content_block_delta", {"type": "content_block_delta", "index": state["i"],
                                                 "delta": {"type": "input_json_delta", "partial_json": ev[1]["arguments"]}})
                    close()
                else:
                    close()
                    send("message_delta", {"type": "message_delta", "usage": self._a_usage(ev[1]),
                                           "delta": {"stop_reason": agentapi.anthropic_stop(ev[2]), "stop_sequence": None}})
                    send("message_stop", {"type": "message_stop"})
        except (HTTPError, EngineError) as e:
            if isinstance(e, EngineError):
                eprint("generation failed:", e)
            send("error", {"type": "error", "error": {"type": "api_error", "message": str(e) if isinstance(e, HTTPError)
                                                      else "generation failed; see the server log"}})


    # OpenAI Responses API (Codex CLI)
    def _r_whole(self, ids, req, meta):
        rt = agentapi.ResponseTurn(meta, self.svc.sess.model_id)
        for ev in self._turn(ids, req, self._check_client):
            self._check_client()
            rt.feed(ev)
        self._json(200, rt.response)

    def _r_stream(self, ids, req, meta):
        rt = agentapi.ResponseTurn(meta, self.svc.sess.model_id)

        def send(e):
            self._check_client()
            self.wfile.write(f"event: {e['type']}\ndata: ".encode() + json.dumps(e).encode() + b"\n\n")

        def alive():
            self._check_client()
            self.wfile.write(b": waiting\n\n")

        self._head(200, "text/event-stream; charset=utf-8")
        try:
            for e in rt.start():
                send(e)
            for ev in self._turn(ids, req, alive):
                if ev[0] == "prefill":
                    alive()
                for e in rt.feed(ev):
                    send(e)
        except (HTTPError, EngineError) as e:
            if isinstance(e, EngineError):
                eprint("generation failed:", e)
            for x in rt.fail(str(e) if isinstance(e, HTTPError) else "generation failed; see the server log"):
                send(x)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows it would let two servers share one port

    def __init__(self, host, port, quiet=False, api_key=None):
        if ":" in host:
            self.address_family = socket.AF_INET6
        self.service, self.quiet, self.local_only = None, quiet, host in ("127.0.0.1", "localhost", "::1")
        self.api_key = api_key or None
        if self.api_key and not self.api_key.isascii():
            raise UserError("the API key must use ASCII characters only")
        self.names = {"localhost", "host.docker.internal"}  # the second: Open WebUI and other apps in Docker Desktop
        if not self.local_only:
            me = socket.gethostname().lower()
            self.names |= {me, me + ".local", socket.getfqdn().lower(), host.lower()}
        super().__init__((host, port), Handler)

    def key_ok(self, path, headers):
        """With an API key, the model endpoints (/v1/...) and the controls (/monitor/...) need it; the dashboard page
        itself does not (it shows no text to other machines, see /stats). Constant-time comparison."""
        if not self.api_key or not path.startswith(("/v1", "/monitor")):
            return True
        import hmac
        auth = headers.get("Authorization", "")
        got = [auth[7:].strip()] if auth.lower().startswith("bearer ") else []
        got.append(headers.get("x-api-key", ""))
        key = self.api_key.encode("utf-8", "surrogateescape")
        return any(hmac.compare_digest(g.encode("latin-1", "replace"), key) for g in got)

    def host_ok(self, header):
        """DNS rebinding: a web page whose own domain name resolves to this machine must not reach the model. So the
        Host must be a name of this machine or an IP address (loopback only, when that is all we listen on)."""
        h = header.strip().lower()
        name = h[1:].split("]")[0] if h.startswith("[") else h.rsplit(":", 1)[0]
        if name.rstrip(".") in self.names:
            return True
        try:
            ip = ipaddress.ip_address(name)
        except ValueError:
            return False
        return not self.local_only or str(ip) in ("127.0.0.1", "::1")

    def handle_error(self, request, client_address):  # dropped connections: one line, no traceback
        if not self.quiet:
            eprint(f"connection error: {sys.exc_info()[1]}")


def cmd_serve(a):
    need_model(a)
    try:
        srv = Server(a.host, a.port, a.quiet, api_key=a.api_key or os.environ.get("POCKETTITAN_API_KEY"))  # before the slow load: a busy port fails at once
    except OSError as e:
        raise UserError(f"cannot listen on {a.host}:{a.port}: {e}") from None
    worker = None
    try:
        if not srv.local_only and not srv.api_key:
            eprint("warning: no authentication or encryption: anyone who can reach this address can use the model "
                   "(set --api-key or POCKETTITAN_API_KEY)")
        elif not srv.local_only:
            eprint("API key required; the connection is not encrypted: use it on your own network (or through a VPN)")

        def load():
            s = prepare(a)
            s.defaults = sampling(a, s.defaults)
            s.think_default = think_of(a)
            return s
        srv.service = Service(load, budget_gb=a.budget_gb)
        from pockettitan import jobs as J
        worker = J.ServerWorker(srv.service.run_job, log=None if a.quiet else eprint)
        host = f"[{a.host}]" if ":" in a.host else a.host
        eprint(f"serving {srv.service.sess.model_id} at http://{host}:{srv.server_address[1]}/v1, "
               f"dashboard at http://{host}:{srv.server_address[1]}/ (Ctrl-C to stop)")
        srv.serve_forever()
    except KeyboardInterrupt:
        eprint("stopping ...")
    finally:
        srv.server_close()
        if worker:
            worker.stop.set()
        if srv.service:
            srv.service.close()  # a running task stops after its current token and goes back in the queue
        if worker:
            worker.t.join(30)
    return 0


def cmd_monitor(a):
    """The dashboard alone: it attaches by itself to whichever engine is running (chat, server, benchmark)."""
    from pockettitan import telemetry
    try:
        srv = Server(a.host, a.port, True)
    except OSError as e:
        raise UserError(f"cannot listen on {a.host}:{a.port}: {e}") from None
    srv.service = telemetry.LiveService()
    eprint(f"dashboard at http://{a.host}:{srv.server_address[1]}/ : it shows whichever model is running "
           f"(live files in {telemetry.LIVE_DIR}); Ctrl-C to stop")
    try:
        while True:  # never down: an unexpected error in the loop is logged and the server goes on
            try:
                srv.serve_forever()
                break
            except KeyboardInterrupt:
                break
            except Exception as e:  # noqa: BLE001
                eprint(f"monitor: {type(e).__name__}: {e} (continuing)")
                time.sleep(1)
    finally:
        srv.server_close()
    return 0


# --------------------------------------------------------------------------------------------------- parser ----
def _pos(kind=float, lo=0.0, hi=math.inf, above=False):
    def conv(s):
        v = kind(s)
        if not (v > lo if above else v >= lo) or v > hi or v in (math.inf, -math.inf):
            raise argparse.ArgumentTypeError(f"{s} is out of range")
        return v
    conv.__name__ = "number" if kind is float else "integer"
    return conv


def _ctx(s):
    if s.strip().lower() == "auto":
        return g.AUTO_CTX
    return _pos(int, 1)(s)


def build_parser():
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("-m", "--model", default=os.environ.get("POCKETTITAN_MODEL"),
                       help="Qwen4 GSQ or MLX model folder (default: $POCKETTITAN_MODEL)")

    eng = argparse.ArgumentParser(add_help=False)
    e = eng.add_argument_group("engine (default: chosen automatically for this machine)")
    e.add_argument("--quality", choices=["exact", "balanced", "fast"], default="exact",
                   help="exact (default): never skip an expert, output identical to the full model; "
                        "balanced: est. perplexity cost <= 1%%; fast: <= 3%%")
    e.add_argument("--vram-gb", type=_pos(), help="expert cache in VRAM")
    e.add_argument("--ram-gb", type=_pos(), help="expert cache in RAM")
    e.add_argument("--budget-gb", type=_pos(above=True), help="cap on RAM + VRAM used in total")
    e.add_argument("--ram-budget-gb", type=_pos(above=True), help="cap on RAM used in total")
    e.add_argument("--vram-budget-gb", type=_pos(above=True), help="cap on VRAM used in total")
    e.add_argument("--max-ctx", type=_ctx, default=g.AUTO_CTX,
                   help="context length in tokens (default: auto, up to 16K on an 8 GB Mac with GSQ)")
    e.add_argument("--skip-tau", type=_pos(hi=1.0), help="skip on-disk experts with router weight below this (0 = off)")
    e.add_argument("--runahead", type=_pos(int, 0, 16), help="layers of runahead at a disk stall (0 = off)")
    e.add_argument("--sub-ranks", type=_pos(int, 0, 512), help="a skipped expert is replaced by a resident one of router rank <= this (E60; 32; 0 = off)")
    e.add_argument("--prefill-tau", type=_pos(hi=1.0), help="skip rule while reading the prompt (E59; 0.15; 0 = off)")
    e.add_argument("--cpu-threads", type=_pos(int, 1), help="threads for CPU experts")
    e.add_argument("--no-cpu-experts", dest="cpu_experts", action="store_false",
                   help="GPU reads RAM experts over PCIe (disables skip rule and runahead)")
    e.add_argument("--os-cache", action="store_true", help="let the OS cache the expert file (uses more RAM)")

    thk = argparse.ArgumentParser(add_help=False)
    t = thk.add_argument_group("thinking (reasoning models: Qwen4, Qwen3.8; ignored by models that do not think)")
    t.add_argument("--thinking", dest="think", type=lambda x: "low" if x == "on" else x,
                   choices=(*g.THINK_LEVELS, "on"), default="low", help="reasoning level (default: low, on = low)")
    t.add_argument("--thinking-budget", dest="think_budget", type=_pos(int, 1), metavar="TOKENS",
                   help="close the thinking after this many tokens")
    t.add_argument("--thinking-time", dest="think_time", type=_pos(above=True), metavar="SECONDS",
                   help="close the thinking after this many seconds")
    t.add_argument("--hide-thinking", action="store_true", help="run/chat: do not print the thinking, only a counter")

    samp = argparse.ArgumentParser(add_help=False)
    s = samp.add_argument_group("sampling (default: the model's generation_config.json)")
    s.add_argument("--temperature", type=_pos(hi=2.0), help="0 = greedy")
    s.add_argument("--top-p", type=_pos(hi=1.0))
    s.add_argument("--top-k", type=_pos(int, 0), help="0 = off")
    s.add_argument("--seed", type=int)

    quiet = argparse.ArgumentParser(add_help=False)
    quiet.add_argument("-q", "--quiet", action="store_true", help="no progress or statistics")
    quiet.add_argument("-v", "--verbose", action="store_true", help="chat: show the settings, warnings and engine messages")

    text = argparse.ArgumentParser(add_help=False)
    text.add_argument("--system", help="system prompt")
    text.add_argument("-n", "--max-tokens", type=_pos(int, 1), help="default: until stop or full context")

    p = argparse.ArgumentParser(prog="pockettitan", parents=[model, text, eng, thk, samp, quiet],
                                allow_abbrev=False, usage="pockettitan [options] [COMMAND ...]",
                                description="Run pockettitan to chat. Use pockettitan --offline to disable tools "
                                            "or pockettitan --folder . to work in the current folder.")
    p.add_argument("--version", action="store_true", help="print the version and exit")
    p.add_argument("--folder", metavar="FOLDER", help="folder for approved file operations (default: ~/.pockettitan/files)")
    p.add_argument("--offline", action="store_true", help="disable all chat tools, including network access")
    p.add_argument("--anticipate", action="store_true",
                   help="experimental: read fixed instructions while you type (can change output)")
    p.add_argument("--search-provider", choices=("bing", "duckduckgo"), help="web search service (default: bing)")
    p.set_defaults(fn=cmd_chat)
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND",
                           parser_class=functools.partial(argparse.ArgumentParser, allow_abbrev=False))
    d = sub.add_parser("doctor", parents=[model, eng], help="check hardware and model, show the chosen settings")
    d.add_argument("--disk-test", action="store_true", help="measure the disk now (reads 64 MB)")
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=cmd_doctor)
    k = sub.add_parser("pack", parents=[model], help="prepare a model (once): write its experts to one file")
    k.add_argument("--out", help="no longer used: every system packs into the model directory")
    k.add_argument("--force", action="store_true", help="pack again")
    k.set_defaults(fn=cmd_pack)
    r = sub.add_parser("run", parents=[model, text, eng, thk, samp, quiet], help="answer one prompt")
    r.add_argument("prompt", nargs="*", help="the prompt; none or '-' reads standard input")
    r.set_defaults(fn=cmd_run)
    jb = sub.add_parser("job", parents=[model, text, eng, thk, samp, quiet],
                        help="queue tasks for the big model and let it work through them (add, list, run)")
    jb.add_argument("action", choices=["add", "list", "run"])
    jb.add_argument("task", nargs="*", help="add: the task (or on standard input)")
    jb.add_argument("-f", "--file", action="append", help="add: a file to include (repeatable)")
    jb.add_argument("-o", "--out", help="add: where to write the answer (default: in the jobs folder)")
    jb.set_defaults(fn=cmd_job)
    mc = sub.add_parser("mcp", help="MCP server (stdio) for agent apps: lets your everyday model delegate hard tasks "
                                    "to the big model of a running `pockettitan serve`")
    mc.add_argument("--url", default="http://127.0.0.1:8000", help="the server (default %(default)s)")
    mc.add_argument("--api-key", dest="api_key", help="its API key (or POCKETTITAN_API_KEY)")
    mc.set_defaults(fn=cmd_mcp)
    v = sub.add_parser("serve", parents=[model, eng, thk, samp, quiet], help="OpenAI-compatible HTTP server")
    v.add_argument("--host", default="127.0.0.1", help="address to listen on (default %(default)s: this machine only)")
    v.add_argument("--port", type=_pos(int, 0, 65535), default=8000, help="default %(default)s")
    v.add_argument("--api-key", dest="api_key", help="require this key from clients (or set POCKETTITAN_API_KEY): for "
                   "serving another machine of yours, e.g. --host 0.0.0.0 --api-key <secret>")
    v.set_defaults(fn=cmd_serve)
    mo = sub.add_parser("monitor", help="dashboard that follows whichever model is running (chat, server, benchmarks)")
    mo.add_argument("--host", default="127.0.0.1")
    mo.add_argument("--port", type=_pos(int, 0, 65535), default=8765, help="default %(default)s")
    mo.set_defaults(fn=cmd_monitor)
    return p


def main(argv=None):
    for f in (sys.stdin, sys.stdout, sys.stderr):  # Windows consoles and pipes default to a legacy code page
        with contextlib.suppress(AttributeError, ValueError, OSError):
            f.reconfigure(encoding="utf-8", errors="replace")
    p = build_parser()
    words = sys.argv[1:] if argv is None else list(argv)
    if words[:1] == ["chat"]:
        p.error("Start with pockettitan alone. Use pockettitan --folder PATH to choose a folder.")
    a = p.parse_args(words)
    if a.version:
        from importlib.metadata import PackageNotFoundError, version
        try:
            print("pockettitan", version("pockettitan"))
        except PackageNotFoundError:
            print("pockettitan (not installed)")
        return 0
    if a.cmd and words[0] != a.cmd:
        p.error("Place the command before its options.")
    if argv is None and sys.platform == "darwin" and a.cmd in (None, "run", "serve", "doctor", "job"):
        # An editable installation may live in a lightweight Python outside the project environment.
        from importlib.util import find_spec
        root = Path(__file__).resolve().parents[1]
        env = root / ".venv"
        python = env / "bin" / "python"
        if (find_spec("mlx") is None and (root / "pyproject.toml").is_file()
                and python.is_file() and Path(sys.prefix).resolve() != env.resolve()):
            os.execv(str(python), [str(python), "-I", "-m", "pockettitan.cli", *words])
    if getattr(a, "budget_gb", None) and (a.ram_budget_gb or a.vram_budget_gb):
        p.error("--budget-gb excludes --ram-budget-gb and --vram-budget-gb")
    try:
        return a.fn(a)
    except UserError as e:
        debug()
        eprint(f"error: {e}")
        return 2
    except Exception as e:  # noqa: BLE001
        debug()
        eprint(f"error: {g.brief(e)} (POCKETTITAN_DEBUG=1 shows details)")
        return 1
    except KeyboardInterrupt:
        eprint("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
