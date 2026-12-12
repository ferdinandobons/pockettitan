"""The terminal chat's screen (`pockettitan`): a header, one status line for every wait (loading, reading the
message, thinking), the answer, and one short line per answer; warnings only when something is wrong (the Mac swapping
or hot, memory tight, the chat nearly full); /stats with a verdict first. Plain text when the stream is not a terminal
(pipes, tests) or NO_COLOR is set. Only the standard library: stock macOS Terminal, any terminal with ANSI colours."""
import contextlib
import ctypes
import os
import re
import signal
import subprocess
import sys
import threading
import time

DIM, RESET, BOLD, CYAN, YELLOW, RED = "\x1b[2m", "\x1b[0m", "\x1b[1m", "\x1b[36m", "\x1b[33m", "\x1b[31m"
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
LABEL = 9  # the label column: "  label    value"
WARN_FREE_PCT, WARN_CTX = 15, 0.85  # warn under this much free Mac memory, and above this share of the context
# System-wide swap deltas over a turn. Low free RAM alone is reported only in /stats.
SWAP_IN_WARN = 32 << 20
SWAP_OUT_WARN = 256 << 20



def eprint(*a, **k):
    k.setdefault("flush", True)
    print(*a, file=sys.stderr, **k)


def ansi_ok(stream):
    if not stream.isatty() or os.environ.get("NO_COLOR"):
        return False
    if os.name == "nt":
        try:
            k = ctypes.windll.kernel32
            h, mode = k.GetStdHandle(-12 if stream is sys.stderr else -11), ctypes.c_uint32()
            return bool(k.GetConsoleMode(h, ctypes.byref(mode)) and k.SetConsoleMode(h, mode.value | 4))
        except Exception:  # noqa: BLE001
            return False
    return True


def _link(s, start, final):
    """Return (end, display), None for an incomplete link, or False for literal text."""
    end = s.find("]", start + 1, start + 258)
    if end < 0:
        return None if not final and len(s) - start <= 257 and "\n" not in s[start:] else False
    label = s[start+1:end]
    if not label or "\n" in label or "[" in label:
        return False
    rest = s[end+1:end+10]
    prefixes = ("(https://", "(http://")
    if not rest.startswith(prefixes):
        return None if not final and any(x.startswith(rest) for x in prefixes) else False
    depth = 1
    for i in range(end + 2, min(len(s), end + 771)):
        c = s[i]
        if c.isspace():
            return False
        depth += int(c == "(") - int(c == ")")
        if depth:
            continue
        url = s[end+2:i]
        from pockettitan.web_search import _result_url
        if _result_url(url) != url:
            return False
        return i + 1, (label, url)
    return None if not final and len(s) < end + 771 else False


def terminal_link(label, url, color):
    """Use a visible destination even when the terminal supports OSC 8."""
    from urllib.parse import urlsplit
    host = urlsplit(url).netloc
    if color and os.environ.get("TERM_PROGRAM") in ("iTerm.app", "WezTerm", "vscode", "ghostty"):
        name = label if label.lower().removeprefix("www.") == host.lower().removeprefix("www.") else f"{label} · {host}"
        if not any(ord(c) < 32 or ord(c) in range(127, 160) for c in name):
            return f"\x1b]8;;{url}\x1b\\{name}\x1b]8;;\x1b\\"
    return url


class AnswerWriter:
    """Small streaming Markdown subset. Only defer ambiguous delimiters, never a line.
    Reset styles on each write so cancellation cannot colour the prompt or a warning.
    """
    def __init__(self, enabled=True):
        self.enabled = enabled and ansi_ok(sys.stdout)
        self.terminal = enabled and (self.enabled or sys.stdout.isatty())
        self.pending = self.prev = ""
        self.warning = False
        self.start = True
        self.fence = self.code = self.bold = self.italic = self.heading = False

    def write(self, text, final=False):
        if not self.terminal:
            if text:
                print(text, end="", flush=True)
            return
        s, self.pending = self.pending + text, ""
        out, active = [], ""

        def put(value):
            nonlocal active
            style = (CYAN if self.code else
                     (BOLD if self.heading or self.bold else "") + ("\x1b[3m" if self.italic else ""))
            if self.enabled and active != style:
                out.append((RESET if active else "") + style)
                active = style
            out.append(value)

        i = 0
        while i < len(s):
            c = s[i]
            if c == "[" and not (self.code or self.fence) and self.prev not in ("!", "\\"):
                link = _link(s, i, final)
                if link is None:
                    break
                if link:
                    i, (label, url) = link
                    put(terminal_link(label, url, self.enabled))
                    self.prev = ")"
                    self.start = False
                    continue
            if self.warning and c not in ("\ufe0e", "\ufe0f"):
                if not c.isspace():
                    put(" ")
                self.warning = False
            if c == "⚠" and not (self.code or self.fence):
                self.warning = True
            if c == "\n":
                self.heading = self.bold = self.italic = self.code = False
                self.start = True
                put(c)
            elif self.start and c in " \t":
                put(c)
            elif self.start and c == "`" and (s.startswith("```", i) or "```".startswith(s[i:])):
                if len(s) - i < 3 and not final:
                    break
                if s.startswith("```", i):
                    self.fence = not self.fence
                    put("```")
                    i += 2
                else:
                    put(s[i:])
                    i = len(s) - 1
                self.start = False
            elif self.fence:
                self.start = False
                put(c)
            elif c == "`":
                if not self.enabled:
                    put(c)
                self.code = not self.code
                self.start = False
            elif self.code or not self.enabled:
                self.start = False
                put(c)
            elif c == "\\":
                if i + 1 == len(s) and not final:
                    break
                if s[i+1:i+2] in ("*", "`", "#", "\\"):
                    i += 1
                put(s[i])
                self.start = False
            elif self.start and c == "#":
                j = i
                while j < len(s) and j - i < 7 and s[j] == "#":
                    j += 1
                if j == len(s) and j - i <= 6 and not final:
                    break
                if j - i <= 6 and s[j:j+1] == " ":
                    self.heading = True
                    i = j
                else:
                    put(c)
                self.start = False
            elif c == "*" or (self.start and c == "-"):
                n = 2 if s.startswith("**", i) else 1
                if i + n == len(s) and not final:
                    break
                nxt = s[i+n:i+n+1]
                closing = (self.bold if n == 2 else self.italic) and not self.prev.isspace()
                if self.start and n == 1 and nxt == " ":
                    put("•")
                elif c == "*" and (closing or (nxt and not nxt.isspace() and nxt not in "*./"
                                             and not self.prev.isalnum())):
                    if n == 2:
                        self.bold = not self.bold
                    else:
                        self.italic = not self.italic
                else:
                    put(s[i:i+n])
                self.start = False
                i += n - 1
            else:
                self.start = False
                put(c)
            self.prev = s[i]
            i += 1
        self.pending = s[i:]
        if out:
            print("".join(out) + (RESET if active else ""), end="", flush=True)

    def finish(self):
        self.write("", final=True)


class Style:
    def __init__(self, stream=None):
        self.on = ansi_ok(stream or sys.stderr)

    @staticmethod
    def width():
        try:  # the screen is on standard error: its width, also when standard output is a pipe
            cols = os.get_terminal_size(sys.stderr.fileno()).columns
        except (OSError, ValueError, AttributeError):  # not a terminal (pipes, tests)
            cols = 80
        return max(30, min(80, cols or 80))

    def c(self, code, s):
        return code + s + RESET if self.on else s

    def dim(self, s):
        return self.c(DIM, s)

    def row(self, label, value, colour=None, cut=True):
        """`  label    value`, cut to the terminal's width (cut=False: whole, wrapped by the terminal)."""
        lab = f"  {label:<{LABEL}}"
        if cut:
            value = fit(value, self.width() - len(lab))
        return self.c(colour or DIM, lab) + value

    def startup(self, model, engine):
        """One title per chat. Leave pipes and non-graphics terminals readable."""
        model = "".join(c for c in model if c.isprintable())
        if not self.on or self.width() < 42 or os.environ.get("TERM") == "dumb":
            return "PocketTitan" + (" / " if len(model) + 14 <= self.width() else "\n") + model
        lines = [""]
        if (os.environ.get("TERM_PROGRAM") == "iTerm.app"
                and not any(os.environ.get(k) for k in ("TMUX", "STY", "SSH_CONNECTION"))):
            import base64
            from pathlib import Path
            try:
                image = Path(__file__).with_name("titan.png").read_bytes()
            except OSError:
                pass
            else:
                data = base64.b64encode(image).decode("ascii")
                lines.append("  \x1b]1337;File=inline=1;height=3;preserveAspectRatio=1:" + data + "\x07")
        badge = self.c(BOLD + "\x1b[30;43m", "  P O C K E T  T I T A N  ")
        backend = "MLX · Metal" if engine in ("mlx", "mlx-dense") else "CUDA" if engine == "fast" else ""
        lines.extend(["  " + badge + ("  " + self.dim(backend) if backend else ""), "",
                      self.row("model", model, cut=False)])
        return "\n".join(lines)

    def section(self, name):
        return self.c(DIM if name == "Thinking" else BOLD + CYAN, f"[{name}]")

    def summary(self, text):
        """Wrap between complete metrics, including on narrow terminals."""
        line, rows = "[Stats]", []
        for item in text.split(" · "):
            sep = " " if line == "[Stats]" else " · "
            if len(line + sep + item) > self.width():
                rows.append(line)
                line = item
            else:
                line += sep + item
        return self.dim("\n".join(rows + [line]))

    def rule(self, text=None, title=None):
        """A thin line; with `text` in it (dim) or a bold `title`."""
        w = self.width()
        if title:
            return self.dim("── ") + self.c(BOLD + CYAN, title) + self.dim(" " + "─" * max(0, w - len(title) - 4))
        if text:
            text = fit(text, w - 6)
            return self.dim("── " + text + " " + "─" * max(0, w - len(text) - 4))
        return self.dim("─" * w)


def fit(text, room):
    """Drop ` · `-separated items from the right until text fits room columns."""
    parts = text.split(" · ")
    while len(parts) > 1 and len(" · ".join(parts)) > room:
        parts.pop()
    s = " · ".join(parts)
    return s if len(s) <= room else s[:max(0, room - 1)] + "…"


# ------------------------------------------------------------------------------------------------ machine ----
class _RUsage(ctypes.Structure):  # macOS rusage_info_v2, whole (the kernel writes all of it)
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
        "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime", "diskio_bytesread",
        "diskio_byteswritten")]


def _out(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return ""


def mem_gb():
    """This process's memory (macOS: phys_footprint, what Activity Monitor shows, GPU buffers included), or None."""
    try:
        if sys.platform == "darwin":
            r = _RUsage()
            if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 2, ctypes.byref(r)) == 0:
                return r.phys_footprint / 2**30
        import psutil
        return psutil.Process().memory_info().rss / 2**30
    except Exception:  # noqa: BLE001
        return None


def free_pct():
    """Free memory of the whole machine, % (macOS: as memory_pressure says)."""
    try:
        if sys.platform == "darwin":
            m = re.search(r"(\d+)%", _out(["memory_pressure", "-Q"]))
            return int(m.group(1)) if m else None
        import psutil
        v = psutil.virtual_memory()
        return round(v.available * 100 / v.total)
    except Exception:  # noqa: BLE001
        return None


def swap_io():
    """(bytes read back from swap, bytes moved to swap) since the machine started, or None (counters: the difference
    over an answer matters)."""
    try:
        if sys.platform == "darwin":
            out = _out(["vm_stat"])
            i, o = re.search(r"Swapins:\s+(\d+)", out), re.search(r"Swapouts:\s+(\d+)", out)
            ps = re.search(r"page size of (\d+) bytes", out)
            ps = int(ps.group(1)) if ps else 16384
            return (int(i.group(1)) * ps, int(o.group(1)) * ps) if i and o else None
        import psutil
        sm = psutil.swap_memory()
        return sm.sin, sm.sout
    except Exception:  # noqa: BLE001
        return None


def warn_line(st, text):
    return st.c(YELLOW, f"⚠️  {text}")


_health = [0.0, None]
HEALTH_S = 5.0


def _run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=2,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _mac_health():
    d = {}
    th = _run("pmset", "-g", "therm")
    if th:
        lim = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", th)
        warn = re.search(r"thermal warning level\s*(?:set to|=|:)?\s*(\d+)", th, re.I)
        if lim and int(lim.group(1)) < 100:
            d["thermal"] = "hot"
        elif warn and int(warn.group(1)) > 0:
            d["thermal"] = "warm"
        elif lim or "No thermal warning" in th:
            d["thermal"] = "normal"
        if lim:
            d["cpu_speed_limit"] = int(lim.group(1))
    b = _run("pmset", "-g", "batt")
    if b:
        d["power"] = "battery" if "Battery Power" in b else "plugged in" if "AC Power" in b else None
        m = re.search(r"(\d+)%", b)
        d["battery_pct"] = int(m.group(1)) if m else None
    g = _run("pmset", "-g")
    m = re.search(r"\blowpowermode\s+(\d)", g) or re.search(r"\bpowermode\s+(\d)", g)
    if m:
        d["low_power_mode"] = m.group(1) == "1"
    return d


def machine():
    """Power and thermal hints for the CLI only."""
    now = time.monotonic()
    if _health[1] is not None and now - _health[0] < HEALTH_S:
        return _health[1]
    try:
        if sys.platform == "darwin":
            info = _mac_health()
        else:
            import psutil
            bat = psutil.sensors_battery()
            info = {"power": "plugged in" if bat.power_plugged else "battery"} if bat else {}
    except Exception:  # diagnostics must not interrupt inference
        info = {}
    _health[:] = [now, info]
    return info


def counters(sess):
    """The expert engine's cumulative counters, or None (engines without them)."""
    engine = getattr(sess.eng, "e", sess.eng)
    st = getattr(engine, "stats", None)
    if not isinstance(st, dict) or "uses" not in st:
        return None
    snapshot = {k: st.get(k, 0) for k in ("uses", "hitA", "hitB", "prefetch_used", "tokens")}
    snapshot["bytes_read"] = getattr(getattr(engine, "file", None), "bytes_read", st.get("bytes_read"))
    return snapshot


# ----------------------------------------------------------------------------------------- status line ----
class Status:
    """One line redrawn every 0.15 s while something runs: `  reading  ▕████░░░▏ 30 % · 12 s` or `  thinking ⠋ 8 s`.
    set() changes it from the main thread; the thread only draws. Nothing on a stream that is not a terminal."""

    def __init__(self, st):
        self.st, self.label, self.frac, self.t0 = st, None, None, time.perf_counter()
        self.stop_, self.th = threading.Event(), None

    def set(self, label, frac=None, restart=False):
        if restart or label != self.label:
            self.t0 = time.perf_counter()
        self.label, self.frac = label, frac
        if self.st.on and self.th is None:
            self.th = threading.Thread(target=self._run, daemon=True)
            self.th.start()

    def _line(self):
        label, frac = self.label, self.frac  # read once: the main thread changes them while this one draws
        el, w = time.perf_counter() - self.t0, self.st.width()
        tail = f" · {el:.0f} s"
        if frac is None:
            body = f"{SPIN[int(el * 8) % len(SPIN)]}{tail}"
        else:
            pct = f" {frac * 100:3.0f} %"
            bw = min(24, w - 2 - LABEL - len(pct) - len(tail) - 3)  # one column stays free: a full line would wrap
            if bw >= 8:
                n = int(frac * bw)
                body = "▕" + CYAN + "█" * n + RESET + DIM + "░" * (bw - n) + RESET + "▏" + pct + tail
            else:
                body = pct.strip() + tail
        return f"\r{DIM}  {label:<{LABEL}}{RESET}{body}\x1b[K"

    def _run(self):
        while not self.stop_.wait(0.15):
            if self.label:
                sys.stderr.write(self._line())
                sys.stderr.flush()

    def clear(self):
        """Stop drawing and erase the line (the answer starts, or the wait is over)."""
        if self.th is not None:
            self.stop_.set()
            self.th.join()
            self.th, self.stop_ = None, threading.Event()
            sys.stderr.write("\r\x1b[K")
            sys.stderr.flush()


@contextlib.contextmanager
def loading(st):
    """The model's loading: `opening the model` (time only), then `loading ▕███░░▏ 65 %` while the expert cache fills
    from the disk (fast_mlx.LOAD_PROGRESS)."""
    try:
        from pockettitan import fast_mlx
        prog = fast_mlx.LOAD_PROGRESS
    except Exception:  # noqa: BLE001  (no MLX)
        prog = {}
    prog.clear()
    if not st.on:
        eprint(st.row("loading", "about a minute..."))
    s = Status(st)
    s.set("opening")
    done = threading.Event()

    def follow():  # opening -> loading with a percentage, once the engine says how much it reads
        while not done.wait(0.2):
            if prog.get("total"):
                s.set("loading", min(1.0, prog.get("done", 0) / prog["total"]))
    th = threading.Thread(target=follow, daemon=True)
    th.start()
    try:
        yield
    finally:
        done.set()
        th.join()
        s.clear()


# --------------------------------------------------------------------------------------------- Ctrl+C ----
@contextlib.contextmanager
def soft_ctrl_c(st):
    """During an answer: the 1st Ctrl+C stops it at the next step (the engine's state stays consistent), the 2nd says
    so, the 3rd quits the app (a prompt chunk can take minutes)."""
    flag, n = threading.Event(), [0]

    def handler(*_):
        n[0] += 1
        flag.set()
        if n[0] == 2:
            # flag.inline: the answer (or the shown thinking) is on the cursor's line: do not erase it
            lead = "\n" if getattr(flag, "inline", False) else "\r\x1b[K" if st.on else ""
            try:
                sys.stderr.write(lead + st.row("stopping", "after the current step · Ctrl+C once more quits") + "\n")
                sys.stderr.flush()
            except Exception:  # noqa: BLE001  (the signal arrived inside a write to the same stream)
                pass
        elif n[0] >= 3:
            raise KeyboardInterrupt
    old = signal.signal(signal.SIGINT, handler)
    try:
        yield flag
    finally:
        signal.signal(signal.SIGINT, old)


# ---------------------------------------------------------------------------------------------- answer ----
def generate(sess, ids, a, st, sampling, think, show_thinking):
    """Stream one answer -> (text, thinking, Result). The answer goes to standard output; waits and thinking show on
    standard error (a status line; the thinking itself with /thinking show)."""
    text, thought, res = [], [], None
    writer = AnswerWriter()
    s = Status(st)
    s.set("reading", 0.0)
    shown = False  # the thinking is being printed (show mode)
    t_think = None  # when the thinking started (its length, said when the answer starts)
    with soft_ctrl_c(st) as flag:
        try:
            for kind, v in sess.stream(ids, a.max_tokens, sampling, cancel=flag.is_set, think=think):
                if kind == "prefill":
                    if v[0] < v[1]:
                        s.set("reading", v[0] / v[1])
                    else:
                        s.set("thinking" if sess.thinks(ids) else "writing", restart=True)
                elif kind == "reasoning":
                    thought.append(v)
                    t_think = t_think or time.perf_counter()
                    if show_thinking:
                        if not shown:
                            s.clear()
                            eprint(st.section("Thinking"))
                            shown = flag.inline = True
                        eprint(st.dim(v), end="")
                    else:
                        if s.label != "thinking" and not text:
                            s.set("thinking")
                elif kind == "text":
                    if not text:
                        s.clear()
                        if shown:
                            eprint("\n")
                        elif thought:
                            eprint(st.row("thought", f"for {time.perf_counter() - t_think:.0f} s · /thinking show to see it"))
                        if not a.quiet:
                            eprint(st.section("Answer"))
                        flag.inline = True
                    text.append(v)
                    writer.write(v)
                elif kind == "done":
                    res = v
        finally:
            s.clear()
    writer.finish()
    if text or not shown:
        print(flush=True)
    else:
        eprint()  # stopped inside the shown thinking: end its line
    return "".join(text), "".join(thought), res


def footer(sess, r, ctx_used):
    """The line under an answer: speed, total time, how full the chat is, and why it stopped if not by itself."""
    total = r.ttft_s + r.decode_s
    parts = [f"{r.tok_s:.1f} tokens/s" if r.tok_s else f"{r.completion_tokens} tokens", f"{total:.0f} s",
             f"chat {100 * ctx_used / max(1, sess.max_ctx):.0f} % full"]
    if getattr(r, "prior_model_s", 0):
        parts[1] = f"{total + r.prior_model_s:.0f} s model total"
    memory = mem_gb()
    if memory is not None:
        parts.insert(1, f"{memory:.1f} GB RAM")
    if r.reasoning_s:
        parts.insert(3, f"thought {r.reasoning_s:.0f} s")
    if r.finish_reason == "cancelled":
        parts.insert(0, "stopped by you")
    elif r.finish_reason == "length":
        parts.insert(0, "stopped at the length limit (type continue)")
    return " · ".join(parts)


class ChatWarnings:
    """Show a condition once per episode, after the answer, for this chat only."""

    def __init__(self):
        self.active = set()

    def update(self, used, limit, start, end):
        current = {}
        if start is not None and end is not None:
            incoming, outgoing = end[0] - start[0], end[1] - start[1]
            if incoming >= SWAP_IN_WARN or outgoing >= SWAP_OUT_WARN:
                current["swap"] = "Mac is using swap · close unused apps to free RAM"
        health = machine()
        thermal = health.get("thermal")
        if thermal in ("warm", "hot"):
            current[thermal] = f"Mac is {thermal} · replies may slow down"
        if health.get("low_power_mode"):
            current["power"] = "Low Power Mode is on · replies may slow down"
        if used >= WARN_CTX * limit:
            current["context"] = f"Chat is {100 * used / max(1, limit):.0f}% full · /new starts a fresh chat"
        messages = [msg for key, msg in current.items() if key not in self.active]
        self.active = set(current)
        return messages


def stats(sess, st, r, before, after, ctx_used):
    """/stats: a verdict, then the details on the header's grid."""
    m, fr = mem_gb(), free_pct()
    h = machine()
    issues = []
    if fr is not None and fr < WARN_FREE_PCT:
        issues.append("Mac memory tight")
    if h.get("thermal") in ("warm", "hot"):
        issues.append(f"Mac {h['thermal']}")
    if ctx_used >= WARN_CTX * sess.max_ctx:
        issues.append("chat nearly full")
    L = [st.row("status", ("all good" if not issues else " · ".join(issues)),
                None if not issues else YELLOW)]
    if r is not None:
        L.append(st.row("speed", f"{r.tok_s:.1f} tokens/s · first token after {r.ttft_s:.1f} s · "
                                 f"{r.completion_tokens} tokens"))
    mem = []
    if m is not None:
        mem.append(f"PocketTitan {m:.1f} GB")
    if fr is not None:
        mem.append(f"Mac {fr} % free")
    if mem:
        L.append(st.row("memory", " · ".join(mem)))
    if before and after and after["uses"] > before["uses"]:
        uses = after["uses"] - before["uses"]
        tokens = after["tokens"] - before["tokens"]
        hits = sum(after.get(k, 0) - before.get(k, 0) for k in ("hitA", "hitB", "prefetch_used"))
        detail = f"{100 * hits / uses:.0f} % expert cache hits"
        if tokens > 0 and before["bytes_read"] is not None and after["bytes_read"] is not None:
            delta = after["bytes_read"] - before["bytes_read"]
            if delta >= 0:
                detail += f" · {delta / 1e6 / tokens:.1f} MB read per token (prompt + reply)"
        L.append(st.row("disk", detail))
    L.append(st.row("chat", f"{ctx_used:,} of {sess.max_ctx:,} tokens ({100 * ctx_used / max(1, sess.max_ctx):.0f} % full)"))
    mach = [x for x in ({"normal": "cool", "warm": "warm", "hot": "hot"}.get(h.get("thermal")), h.get("power"),
                        "low power mode" if h.get("low_power_mode") else None) if x]
    if mach:
        L.append(st.row("machine", " · ".join(mach)))
    return "\n".join(L)


HELP = [("/new", "start a new chat"), ("/stats", "speed, memory, disk, machine"),
        ("/thinking low|high|max|model|off", "set reasoning level (on = low)"),
        ("/thinking show|hide", "show what it thinks, or only how long"), ("/help", "this list"), ("/exit", "quit"),
        ("Ctrl+C", "stops an answer (at the prompt: twice quits)"),
        ('"""', "start and end a message of several lines (pasting also works)")]
COMMANDS = "/new · /stats · /thinking · /help · /exit"


def help_text(st):
    if st.width() < 65:
        import textwrap
        return "\n".join(st.c(BOLD, k) + "\n" + textwrap.fill(v, width=st.width(), initial_indent="  ",
                                                              subsequent_indent="  ") for k, v in HELP)
    w = max(len(k) for k, _ in HELP) + 2
    return "\n".join(st.c(DIM, f"  {k:<{w}}") + v for k, v in HELP)


def error(st, msg):
    return "\n" + st.row("error", msg, RED, cut=False)


def read_message(prompt, prepare=None):
    """One message: a line, with lines pasted together with it (they arrive at once) joined to it; or a block between
    two \"\"\" lines. EOFError / KeyboardInterrupt go to the caller."""
    import select
    eprint()  # Keep the prompt on stderr so redirected answers stay clean.
    eprint(prompt, end="")
    if prepare and sys.stdin.isatty() and not select.select([sys.stdin], [], [], 0.25)[0]:
        prepare()  # terminal line discipline buffers typing. Never consume a partial line.
    line = input("")
    if line.strip() == '"""':
        lines = []
        while True:
            try:
                nxt = input("")
            except EOFError:  # the input ends inside the block: what was written is the message
                if not lines:
                    raise
                return "\n".join(lines)
            if nxt.strip() == '"""':
                return "\n".join(lines)
            lines.append(nxt)
    lines = [line]
    if not sys.stdin.isatty():
        return line
    try:
        while select.select([sys.stdin], [], [], 0.05)[0]:
            lines.append(input(""))
    except (OSError, ValueError, EOFError):  # not a real file (tests) or closed: the line alone
        pass
    return "\n".join(lines)
