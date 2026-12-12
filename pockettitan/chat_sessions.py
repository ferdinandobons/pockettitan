"""Darwin chat admission. The kernel owns the live records, including after a crash."""
import contextlib
import os
from pathlib import Path
import signal
import stat
import struct
import sys
import time

from pockettitan.generate import UserError

# Darwin struct flock: off_t start, len; pid_t pid; short type, whence.
_FLOCK = struct.Struct("@qqihh")


def owner(fd, start=1, length=0):
    import fcntl
    query = _FLOCK.pack(start, length, 0, fcntl.F_WRLCK, os.SEEK_SET)
    offset, size, pid, kind, _ = _FLOCK.unpack(fcntl.fcntl(fd, fcntl.F_GETLK, query))
    if kind == fcntl.F_UNLCK:
        return None
    if pid <= 1 or offset != pid or size != 1 or kind != fcntl.F_WRLCK:
        raise UserError("Unknown chat lock. Close the other terminal manually.")
    return pid


def decide(pid):
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        return "cancel"
    print(f"\n[Active chat] PocketTitan PID {pid}\n"
          "Running both chats uses extra RAM and may slow down your Mac.\n"
          f"Type close {pid} to end that chat and lose its unsaved conversation,\n"
          "keep to run both, or press Enter to cancel > ", end="", file=sys.stderr, flush=True)
    try:
        return input("").strip().lower()
    except EOFError:
        return "cancel"


@contextlib.contextmanager
def admission():
    """Serialize simultaneous starts before model loading. Never trust a saved PID."""
    if sys.platform != "darwin":
        yield True
        return
    import fcntl
    home = Path(os.environ.get("POCKETTITAN_HOME") or Path.home() / ".pockettitan")
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(home / "chat.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1 or info.st_mode & 0o077:
            raise UserError("The chat lock must be a private regular file owned by you.")
        # Byte zero protects the check and registration. Each session holds its PID byte until exit.
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, 0)
        except BlockingIOError:
            raise UserError("Another chat is starting. Finish its prompt and try again.") from None
        while (pid := owner(fd)) is not None:
            action = decide(pid)
            if action == "keep":
                break
            if action != f"close {pid}":
                yield False
                return
            if owner(fd, pid, 1) != pid:
                continue
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 8
            while owner(fd, pid, 1) == pid:
                if time.monotonic() >= deadline:
                    raise UserError("The other chat is still closing. No new model loaded.")
                time.sleep(0.1)
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, os.getpid())
        fcntl.lockf(fd, fcntl.LOCK_UN, 1, 0)
        yield True
    finally:
        os.close(fd)
