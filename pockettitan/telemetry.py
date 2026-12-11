"""Live state of every running engine, for the dashboard.

Each engine process (chat, server, benchmark, quality run) writes a small JSON file about once a second to
~/.pockettitan/live/<pid>.json ($POCKETTITAN_LIVE_DIR; POCKETTITAN_LIVE=0 turns it off), ~1.3 KB. The expert map (~66 KB)
goes to <pid>.map.json, only when it is recomputed (every 10 s). `pockettitan monitor` serves the dashboard and shows the
most recent file of a process that is still alive, so the page attaches by itself to whatever model is running.
Cost on the engine: ~2 ms a second, plus ~10 ms every 10 s for the map.
"""
import json
import os
import sys
import time
from pathlib import Path

LIVE_DIR = Path(os.environ.get("POCKETTITAN_LIVE_DIR") or Path.home() / ".pockettitan" / "live")
EVERY_S, MAP_EVERY_S, MAP_S = 1.0, 10.0, 300  # write period; expert map period; expert map window


class Publisher:
    """Writes the live state of one engine. tick() is called by the engine between tokens (its own thread)."""

    def __init__(self, eng, model_id):
        self.eng, self.model = eng, model_id
        self.path = LIVE_DIR / f"{os.getpid()}.json"
        self.map_path = LIVE_DIR / f"{os.getpid()}.map.json"
        self.started, self.last, self.last_map, self.map, self.map_at = time.time(), 0.0, 0.0, None, None
        self.map_dirty = False
        self.uses = []  # (time, copy of eng.uses): the map shows the uses of the last MAP_S seconds
        self.extra = {}  # set by the server: its live phase and answer history
        self.cmd = " ".join(Path(sys.argv[0]).name if i == 0 else a for i, a in enumerate(sys.argv))[:300]
        self.ok, self.fails = True, 0

    def tick(self, force=False):
        now = time.time()
        if not self.ok or (not force and now - self.last < EVERY_S):
            return
        self.last = now
        try:
            self._write(now)
            self.fails = 0
        except PermissionError:  # Windows: the monitor is reading the file right now; the next tick writes it
            pass
        except Exception:  # noqa: BLE001  telemetry must never stop the engine
            self.fails += 1
            self.ok = self.fails < 20  # a passing problem (disk full a moment) does not turn the dashboard off

    def _expert_map(self, now):
        from pockettitan import monitor as mo
        eng = self.eng
        if not hasattr(eng, "uses"):
            return mo.expert_map(eng)
        cur = mo.uses_array(eng)  # 4 bytes an expert: 31 snapshots of the 80B are 3 MB
        if self.uses and (cur < self.uses[-1][1]).any():
            self.uses = []  # the counts went back: start the window again
        self.uses.append((now, cur))
        while len(self.uses) > 1 and self.uses[1][0] <= now - MAP_S:
            self.uses.pop(0)
        t0, base = self.uses[0]
        m = mo.expert_map(eng, counts=cur - base)
        return m and dict(m, window_s=round(now - t0))

    @staticmethod
    def _put(path, text):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, path)

    def _write(self, now):
        from pockettitan import monitor as mo
        if now - self.last_map >= MAP_EVERY_S:
            self.last_map, self.map = now, self._expert_map(now)
            self.map_at, self.map_dirty = round(now, 3), self.map is not None
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        if self.map_dirty:  # written once per recompute, not every second
            self._put(self.map_path, json.dumps(dict(self.map, at=self.map_at)))
            self.map_dirty = False
        snap = mo.engine_snapshot(self.eng)
        tokens = snap["counters"].get("tokens", 0)
        d = dict(pid=os.getpid(), model=self.model, cmd=self.cmd, started=self.started, at=now,
                 phase=getattr(self.eng, "phase", "decode"), tokens=tokens, engine=snap, map_at=self.map_at,
                 process=mo.process_memory(), gpu=mo.gpu_memory(), platform=mo.platform_info(),
                 text=getattr(self.eng, "live_text", None), progress=_progress(self.eng), **self.extra)
        self._put(self.path, json.dumps(d, default=str))

    def close(self):
        for f in (self.path, self.map_path, self.path.with_name(self.path.name + ".tmp"),
                  self.map_path.with_name(self.map_path.name + ".tmp")):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass


def _progress(eng):
    """Prompt tokens read so far and in all, from the engine's live_text but without the text itself: /stats drops
    the text for other machines, the user dashboard still shows the reading progress (chat runs have no server phase)."""
    lt = getattr(eng, "live_text", None)
    if not isinstance(lt, dict):
        return None
    return dict(read=lt.get("read", 0), prompt_tokens=lt.get("prompt_tokens", 0), done=bool(lt.get("done")))


def attach(eng, model_id):
    """A Publisher for this engine, or None when turned off. Also makes sure a dashboard server is running."""
    if os.environ.get("POCKETTITAN_LIVE", "1") == "0":
        return None
    try:
        ensure_monitor()
    except Exception:  # noqa: BLE001  never a reason to stop the engine
        pass
    return Publisher(eng, model_id)


MONITOR_PORT = int(os.environ.get("POCKETTITAN_MONITOR_PORT", "8765"))


def _code_id():
    """A fingerprint of the monitor's code (page + server side): a monitor left running from older code is replaced."""
    import hashlib
    h = hashlib.sha1()
    here = Path(__file__).resolve().parent
    for n in ("dashboard.html", "dashboard_dev.html", "telemetry.py", "cli.py", "monitor.py"):
        try:
            h.update((here / n).read_bytes())
        except OSError:
            pass
    return h.hexdigest()[:12]


CODE_ID = _code_id()


def _monitor_code(port):
    """-> the code id of our monitor on `port`, "" for one too old to say, None if what listens is not our monitor."""
    import json as js
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
            d = js.loads(r.read())
    except Exception:  # noqa: BLE001
        return None
    if d.get("monitor") is True:
        return d.get("code", "")
    return None


def ensure_monitor(port=MONITOR_PORT):
    """Start `pockettitan monitor` on 127.0.0.1:port as its own process (it outlives this one) unless something already
    listens there. POCKETTITAN_MONITOR=0 turns it off. -> True if started."""
    import socket
    import subprocess
    if os.environ.get("POCKETTITAN_MONITOR", "1") == "0":
        return False
    def busy():
        with socket.socket() as c:
            c.settimeout(0.3)
            return c.connect_ex(("127.0.0.1", port)) == 0
    if busy():
        code = _monitor_code(port)
        if not code or code == CODE_ID:
            return False  # our monitor with this code, a server's dashboard, or something else: leave it
        import urllib.request  # our monitor, older code: ask it to quit, then start this one
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/monitor/quit", data=b"", method="POST", headers={"X-PocketTitan": "quit"}),
                                   timeout=1.0).read()
        except Exception:  # noqa: BLE001
            return False
        for _ in range(30):
            if not busy():
                break
            time.sleep(0.1)
        else:
            return False
    log = LIVE_DIR.parent / "monitor.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pockettitan.cli", "monitor", "--port", str(port)]
    with open(log, "ab") as out:
        kw = dict(cwd=str(Path(__file__).resolve().parents[1]), stdin=subprocess.DEVNULL, stdout=out,
                  stderr=subprocess.STDOUT, close_fds=True)
        if sys.platform != "win32":
            kw["start_new_session"] = True
            subprocess.Popen(cmd, **kw)
            return True
        base = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED_PROCESS, NEW_PROCESS_GROUP, NO_WINDOW
        try:  # out of the parent's job too, so a kill-on-close job does not take the dashboard with it
            subprocess.Popen(cmd, creationflags=base | 0x01000000, **kw)  # CREATE_BREAKAWAY_FROM_JOB
        except OSError:  # the job forbids breaking away
            subprocess.Popen(cmd, creationflags=base, **kw)
    return True


# ------------------------------------------------------------------------------------------- the reader side ----
def _alive(pid):
    from pockettitan import monitor as mo
    ps = mo._psutil()
    if ps:
        return ps.pid_exists(pid)
    if sys.platform == "win32":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


_last = {}  # pid -> last state read: a file being replaced at this instant does not make the engine vanish


def current():
    """The live state of the running engine updated most recently, or None. Files of dead processes are removed."""
    best = None
    files = list(LIVE_DIR.iterdir()) if LIVE_DIR.is_dir() else []
    for f in files:  # leftovers of dead processes: <pid>.map.json, <pid>.json.tmp, older <pid>.tmp
        if f.name.endswith(".tmp") or f.name.endswith(".map.json"):
            try:
                if not _alive(int(f.name.split(".")[0])):
                    f.unlink()
            except (ValueError, OSError):
                pass
    for f in files:
        if not f.name.endswith(".json") or f.name.endswith(".map.json"):
            continue
        try:
            pid = int(f.stem)
        except ValueError:
            continue
        if not _alive(pid):
            _last.pop(pid, None)
            try:
                f.unlink()
            except OSError:
                pass
            continue
        try:
            d = _last[pid] = json.loads(f.read_text())
        except (OSError, ValueError):
            d = _last.get(pid)  # being replaced right now
            if d is None:
                continue
        if best is None or d.get("at", 0) > best.get("at", 0):
            best = d
    return best


def read_map(pid):
    """The last expert map written by process `pid`, or None."""
    try:
        return json.loads((LIVE_DIR / f"{pid}.map.json").read_text())
    except (OSError, ValueError):
        return None


PASS = ("context_tokens", "last_error", "answers_total", "prompt_states", "heartbeat")  # engine fields the user page reads when
# an engine writes them (none does yet): passed through to /stats as they are


class LiveService:
    """The dashboard's /stats for `pockettitan monitor`: the running engine's live file, shaped like Service.stats()."""

    def __init__(self):
        from pockettitan import monitor as mo
        self.gpu, self.created, self.active = mo.GpuProbe(), int(time.time()), 0
        self.prev, self.hist, self.last_pid = None, [], None

    def stats(self, with_map=False):
        """Never raises: on an unexpected error the last good answer is served again (marked stale)."""
        try:
            r = self._stats(with_map)
            self._good = r
            return r
        except Exception as e:  # noqa: BLE001  the dashboard must stay up whatever the live files contain
            last = getattr(self, "_good", None)
            if last is None:
                raise
            return dict(last, stale=f"{type(e).__name__}: {e}")

    def _stats(self, with_map=False):
        from pockettitan import monitor as mo
        d, now = current(), time.time()
        sysm, gpu, health = mo.system_memory(), self.gpu.get(), mo.machine_health()
        if d is None or now - d.get("at", 0) > 3600:  # nothing running (or silent for an hour)
            return dict(model="no model running", now=now, started=self.created, history=self.hist, engine=None,
                        map=None, budget_gb=None, process={}, system=sysm, gpu=gpu, queue=0, platform=mo.platform_info(),
                        live=dict(phase="idle", prompt_tokens=0, prefilled=0, since=now, written=0), watching=None,
                        progress=None, health=health)
        if d["pid"] != self.last_pid:
            self.last_pid, self.prev = d["pid"], None
        quiet = now - d.get("at", now) > 15  # alive but not decoding (a chat waiting for you, a loading benchmark)
        live = d.get("live") or dict(phase=d.get("phase", "decode"), prompt_tokens=0, prefilled=0,
                                     since=d.get("started", now), written=d.get("tokens", 0), started=d.get("started"))
        if quiet:
            live = dict(live, phase="idle", since=d.get("at", now))
        return dict(model=d["model"], now=now, started=d.get("started", self.created), live=live, map_at=d.get("map_at"),
                    history=d.get("history") or [], engine=d.get("engine"), map=read_map(d["pid"]) if with_map else None,
                    budget_gb=d.get("budget_gb"), process=d.get("process") or {}, system=sysm, text=d.get("text"),
                    gpu=(d.get("gpu") or {}) | gpu, queue=d.get("queue"), progress=d.get("progress"),
                    platform=d.get("platform") or mo.platform_info(),
                    watching=dict(pid=d["pid"], cmd=d.get("cmd", ""), age_s=round(now - d.get("at", now), 1),
                                  phase=(d.get("live") or {}).get("phase", d.get("phase"))),  # as written: tells a hung engine
                    health=health, **{k: d[k] for k in PASS if k in d})

    def close(self):
        pass
