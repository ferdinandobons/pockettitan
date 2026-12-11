"""Delegated tasks (GOAL v6): a small everyday model hands a hard task to the big model, which works on it while the
user does something else, on this machine or on another one at home.

Three parts share one folder of job files (~/.pockettitan/jobs, or $POCKETTITAN_HOME/jobs):
  - `pockettitan job add|list|run`: the command line queue;
  - `pockettitan serve`: also takes jobs over HTTP (POST /v1/jobs, GET /v1/jobs[/<id>]) and runs them between chats;
  - `pockettitan mcp`: an MCP server (stdio) that gives an agent app (Claude Code, OpenCode, Cline, ...) the tools
    delegate_task, task_status and task_result, talking to a `serve` on this or another machine.
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

MAX_FILE_CHARS = 400_000  # one included file; the context limit is checked again when the job runs
FIELDS = {"id", "task", "out", "status"}


def jobs_dir():
    d = Path(os.environ.get("POCKETTITAN_HOME") or Path.home() / ".pockettitan") / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def prompt_of(j):
    parts = [j["task"]]
    for f in j.get("files", []):
        parts.append(f"\n\n--- {f['name']} ---\n```\n{f['text']}\n```")
    return "".join(parts)


MAX_JOB_CHARS = 2_000_000  # all the files of one job
LIST_LIMIT = 50


def save(d, j):
    tmp = d / f"{j['id']}.json.tmp"
    tmp.write_text(json.dumps(j, indent=1), encoding="utf-8")
    for i in range(50):  # Windows: the target may be open for reading (a status request) for a moment
        try:
            os.replace(tmp, d / f"{j['id']}.json")
            return
        except PermissionError:
            if i == 49:
                raise
            time.sleep(0.1)


def requeue_running(d):
    """With the queue lock held, a job still marked running was cut off (shutdown, crash): queue it again."""
    for j in load_all(d):
        if j["status"] == "running":
            j["status"] = "queued"
            j["note"] = "interrupted, queued again"
            save(d, j)


def new(d, task, files, out=None, max_tokens=None, source="cli"):
    """Create a queued job; returns it. Files: [dict(name, text)]. The id is unique (exclusive create)."""
    if out and not Path(out).resolve().parent.is_dir():
        raise ValueError(f"the folder of {out} does not exist")
    for n in range(1000):
        jid = time.strftime("%Y%m%d-%H%M%S") + f"-{n:03d}"
        try:
            with open(d / f"{jid}.json", "x", encoding="utf-8") as fh:
                j = dict(id=jid, task=task, files=files, out=str(Path(out).resolve()) if out else str(d / f"{jid}.md"),
                         status="queued", added=time.strftime("%Y-%m-%d %H:%M"), source=source)
                if max_tokens:
                    j["max_tokens"] = int(max_tokens)
                fh.write(json.dumps(j, indent=1))
            return j
        except FileExistsError:
            continue
    raise RuntimeError("could not create a job id")


def load_all(d, warn=None):
    jobs = []
    for p in sorted(d.glob("*.json")):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(j, dict) and FIELDS <= set(j):
                jobs.append(j)
                continue
        except (OSError, ValueError):
            pass
        if warn:
            warn(f"skipping unreadable job file {p.name}")
    return jobs


def load(d, jid):
    if not (isinstance(jid, str) and jid.replace("-", "").isdigit()):
        return None
    p = d / f"{jid}.json"
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return j if isinstance(j, dict) and FIELDS <= set(j) else None


def answer_of(j, inside=None):
    """The answer file; with inside, only when it lies in that folder (the HTTP API must not read other paths)."""
    if inside is not None and Path(j["out"]).resolve().parent != Path(inside).resolve():
        return None
    try:
        return Path(j["out"]).read_text(encoding="utf-8")
    except OSError:
        return None


class Lock:
    """One runner at a time over the queue (`job run` or a server)."""

    def __init__(self, d):
        self.p = d / "run.lock"

    def acquire(self):
        self._clear_stale()
        try:
            fd = os.open(self.p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, self._me().encode())
        os.close(fd)
        return True

    @staticmethod
    def _me():
        try:
            import psutil
            return f"{os.getpid()} {psutil.Process().create_time():.3f}"
        except Exception:  # noqa: BLE001
            return str(os.getpid())

    def _clear_stale(self):
        """A lock left by a process that no longer exists (killed, power cut) is removed."""
        try:
            raw = self.p.read_text().split()
            age = time.time() - self.p.stat().st_mtime
            import psutil
        except (OSError, ImportError):
            return
        if not raw:  # the writer died between creating and writing it
            if age > 10:
                self.p.unlink(missing_ok=True)
            return
        try:
            pid, ctime = int(raw[0]), (float(raw[1]) if len(raw) > 1 else None)
            alive = psutil.pid_exists(pid) and (ctime is None or abs(psutil.Process(pid).create_time() - ctime) < 1)
        except (ValueError, psutil.Error):
            alive = False
        if not alive:  # the process is gone, or its pid now belongs to another one
            self.p.unlink(missing_ok=True)

    def release(self):
        self.p.unlink(missing_ok=True)


def run_one(d, j, generate):
    """generate(prompt, max_tokens) -> (text, finish_reason). Returns False when cancelled (the job is queued again)."""
    j["status"] = "running"
    j.pop("error", None)
    save(d, j)
    t0 = time.time()
    try:
        text, reason = generate(prompt_of(j), j.get("max_tokens"))
        if reason == "cancelled":
            j["status"] = "queued"
            save(d, j)
            return False
        Path(j["out"]).write_text(text + "\n", encoding="utf-8")
    except KeyboardInterrupt:
        j["status"] = "queued"
        save(d, j)
        raise
    except Exception as e:  # noqa: BLE001  one bad task must not block the queue
        j.update(status="failed", error=f"{type(e).__name__}: {e}")
        save(d, j)
        return True
    j.update(status="done", minutes=round((time.time() - t0) / 60, 1), done=time.strftime("%Y-%m-%d %H:%M"))
    if reason not in ("stop", "length"):
        j["note"] = f"finished as {reason}"
    elif reason == "length":
        j["note"] = "stopped at the token limit"
    save(d, j)
    return True


class ServerWorker:
    """In `pockettitan serve`: runs queued jobs one at a time, between chat requests (the service's lock keeps them
    apart). generate(prompt, max_tokens) runs one job through the service."""

    def __init__(self, generate, log=None, poll_s=2.0):
        self.d, self.generate, self.log, self.poll_s = jobs_dir(), generate, log or (lambda m: None), poll_s
        self.stop = threading.Event()
        self.t = threading.Thread(target=self._loop, name="jobs", daemon=True)
        self.t.start()

    def _queued(self):
        """Ids of queued jobs; a file is parsed again only when it changed (the queue keeps every old job)."""
        out = []
        for p in sorted(self.d.glob("*.json")):
            try:
                m = p.stat().st_mtime_ns
            except OSError:
                continue
            if self.seen.get(p.name, (None,))[0] != m:
                try:
                    j = json.loads(p.read_text(encoding="utf-8"))
                    st = j.get("status") if isinstance(j, dict) else None
                except (OSError, ValueError):
                    st = None
                self.seen[p.name] = (m, st)
            if self.seen[p.name][1] == "queued":
                out.append(p.stem)
        return out

    def _loop(self):
        lock, self.seen, first = Lock(self.d), {}, True
        while not self.stop.wait(self.poll_s):
            if first and lock.acquire():  # jobs cut off by a crash go back to the queue
                try:
                    requeue_running(self.d)
                finally:
                    lock.release()
                first = False
            todo = [j for j in (load(self.d, i) for i in self._queued()) if j]
            if not todo or not lock.acquire():
                continue
            try:
                for j in todo:
                    if self.stop.is_set():
                        break
                    cur = load(self.d, j["id"])  # still queued? (it may have been run meanwhile)
                    if not cur or cur["status"] != "queued":
                        continue
                    self.log(f"job {cur['id']}: {cur['task'][:60]!r}")
                    if not run_one(self.d, cur, self.generate):
                        break
                    self.log(f"job {cur['id']}: {cur['status']}")
            except Exception as e:  # noqa: BLE001
                self.log(f"job worker error: {type(e).__name__}: {e}")
            finally:
                lock.release()

    def close(self):
        self.stop.set()


def public(j, with_answer=False):
    out = {k: j.get(k) for k in ("id", "status", "added", "done", "minutes", "error", "note")}
    out["task"] = j["task"][:200]
    if with_answer and j["status"] == "done":
        out["answer"] = answer_of(j, inside=jobs_dir())
    return out


# ------------------------------------------------------------------------------------------------ MCP server ----

TOOLS = [
    {"name": "delegate_task",
     "description": "Hand a hard task to the big local model (PocketTitan): a code or document review, a long "
                    "analysis, a difficult reasoning problem, a second opinion. It is much more capable than you but slow "
                    "(minutes per answer), so use it only when the task needs more intelligence than you have, and keep "
                    "working meanwhile. Write the task so that it stands alone (the big model sees only the task and the "
                    "files), include the files it needs, say what form the answer should take. Returns a task id; get the "
                    "answer later with task_result. Nothing leaves the user's machines.",
     "inputSchema": {"type": "object", "properties": {
         "task": {"type": "string", "description": "the complete task, self-contained"},
         "files": {"type": "array", "items": {"type": "string"},
                   "description": "paths of text files to include (read on this machine)"},
         "max_tokens": {"type": "integer", "description": "longest answer, default 2048"}},
         "required": ["task"]}},
    {"name": "task_status",
     "description": "Status of delegated tasks (queued, running, done, failed). With no id: the recent tasks.",
     "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}},
    {"name": "task_result",
     "description": "The big model's answer to a delegated task, when it is done (otherwise its status).",
     "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
]


class Remote:
    """The jobs API of a `pockettitan serve` (this machine or another)."""

    def __init__(self, url, key=None, timeout=30):
        self.url, self.key, self.timeout = url.rstrip("/"), key, timeout

    def call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if self.key:
            req.add_header("Authorization", "Bearer " + self.key)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310  the user's own server URL
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read().decode())["error"]["message"]
            except Exception:  # noqa: BLE001
                msg = str(e)
            raise RuntimeError(f"PocketTitan server: {msg}") from None
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise RuntimeError(f"cannot reach the PocketTitan server at {self.url} ({e}); start it with "
                               f"`pockettitan serve --model ...`") from None


def _text(s, error=False):
    return {"content": [{"type": "text", "text": s}], "isError": error}


def _q(x):
    import urllib.parse
    return urllib.parse.quote(str(x), safe="")


def call_tool(remote, name, args):
    if name == "delegate_task":
        task = args.get("task")
        if not isinstance(task, str) or not task.strip():
            return _text("task is required", True)
        files, paths = [], args.get("files") or []
        if not (isinstance(paths, list) and all(isinstance(f, str) for f in paths)):
            return _text("files must be a list of paths", True)
        for f in paths:
            try:
                t = Path(f).read_text(encoding="utf-8", errors="replace")
            except OSError as e:
                return _text(f"cannot read {f}: {e}", True)
            if len(t) > MAX_FILE_CHARS:
                return _text(f"{f} is too long ({len(t)} characters, limit {MAX_FILE_CHARS})", True)
            files.append(dict(name=Path(f).name, text=t))
        body = dict(task=task, files=files)
        if args.get("max_tokens"):
            body["max_tokens"] = args["max_tokens"]
        j = remote.call("POST", "/v1/jobs", body)
        return _text(f"Delegated as task {j['id']} ({j['status']}). The big model takes minutes; check it later with "
                     f"task_result(id=\"{j['id']}\") and carry on meanwhile.")
    if name == "task_status":
        if args.get("id"):
            return _text(json.dumps(remote.call("GET", f"/v1/jobs/{_q(args['id'])}"), indent=1))
        return _text(json.dumps(remote.call("GET", "/v1/jobs")["data"][-10:], indent=1))
    if name == "task_result":
        j = remote.call("GET", f"/v1/jobs/{_q(args.get('id', ''))}")
        if j["status"] == "done":
            return _text(j.get("answer") or "")
        extra = f": {j['error']}" if j.get("error") else ""
        return _text(f"task {j['id']} is {j['status']}{extra}", j["status"] == "failed")
    return _text(f"unknown tool {name}", True)


def mcp_serve(remote, rin=None, wout=None, version="0"):
    """MCP over stdio: one JSON-RPC message per line."""
    rin, wout = rin or sys.stdin, wout or sys.stdout

    def send(obj):
        wout.write(json.dumps(obj) + "\n")
        wout.flush()

    for line in rin:
        line = line.strip()
        if not line:
            continue
        try:
            m = json.loads(line)
        except ValueError:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        if not isinstance(m, dict):
            continue
        mid, method, p = m.get("id"), m.get("method"), m.get("params") or {}
        if mid is None:  # a notification
            continue
        try:
            if method == "initialize":
                res = {"protocolVersion": p.get("protocolVersion", "2025-06-18"),
                       "capabilities": {"tools": {}},
                       "serverInfo": {"name": "pockettitan", "version": version},
                       "instructions": "Delegate hard tasks to the big local model with delegate_task; it is slow, "
                                       "so keep working and fetch the answer later with task_result."}
            elif method == "ping":
                res = {}
            elif method == "tools/list":
                res = {"tools": TOOLS}
            elif method == "tools/call":
                try:
                    res = call_tool(remote, p.get("name"), p.get("arguments") or {})
                except RuntimeError as e:
                    res = _text(str(e), True)
            else:
                send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}})
                continue
            send({"jsonrpc": "2.0", "id": mid, "result": res})
        except Exception as e:  # noqa: BLE001
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}})
