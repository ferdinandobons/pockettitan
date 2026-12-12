"""The engine's state after a long system prompt, kept on disk between sessions and server restarts.

Coding agents start every session with the same instructions and tool list (10,000-25,000 tokens), which a model larger
than memory reads at a few tokens per second. The state after that block (attention keys and values up to there, plus
the recurrent layers' state) is saved once; a later prompt that starts with exactly the same tokens loads it and reads
only what follows. The block is the first message: from the start to the second turn marker (<|im_start|>).

Files: ~/.pockettitan/prompts/<key>.json (the tokens, for an exact check) and <key>.state (the engine's own format).
The key covers the model and the settings that change the state, so another model or setting never matches."""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

MIN_TOKENS = 2048     # shorter blocks are read quickly enough
KEEP = 4              # files kept (the most recently used); older ones are removed
DISK_SPARE_GB = 5.0   # never write when the disk would keep less free space than this


def boundary(ids, turn_id, min_tokens=MIN_TOKENS):
    """Position where the second message starts (end of the first, which carries the instructions and tools), or None."""
    if turn_id is None or not ids or ids[0] != turn_id:
        return None
    try:
        b = ids.index(turn_id, 1)
    except ValueError:
        return None
    return b if min_tokens <= b < len(ids) - 1 else None


def system_block(ids, turn_id, header, ending, user_start, chunk):
    """Whole prefill chunks in Qwen4's second system message, after its short built-in header."""
    if (turn_id is None or not ids or ids[0] != turn_id or not header or not ending or not user_start
            or chunk <= 0):
        return None
    try:
        start = ids.index(turn_id, 1)
        end = ids.index(turn_id, start + 1)
    except ValueError:
        return None
    pos = (end // chunk) * chunk
    if (start >= MIN_TOKENS or pos < MIN_TOKENS or ids[:len(header)] != header
            or ids[start:start + len(header)] != header or ids[end:end + len(user_start)] != user_start
            or ids[start-len(ending):start] != ending or ids[end-len(ending):end] != ending):
        return None
    return pos


class PromptStore:
    def __init__(self, root, tag, keep=KEEP, spare_gb=DISK_SPARE_GB):
        self.root, self.tag, self.keep, self.spare_gb = Path(root), tag, keep, spare_gb

    def _key(self, ids):
        h = hashlib.sha256(self.tag.encode())
        h.update(json.dumps(list(ids)).encode())
        return h.hexdigest()[:32]

    def _files(self, ids, ext=".state"):
        k = self._key(ids)
        return self.root / f"{k}.json", self.root / f"{k}{ext}"

    def has(self, ids, ext=".state"):
        meta, state = self._files(ids, ext)
        try:
            return state.exists() and json.loads(meta.read_text())["ids"] == list(ids)
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def load(self, eng, ids):
        """Load the state after ids into eng. -> True when loaded (eng then holds exactly ids); None when there is no
        file (eng untouched); False when loading failed (eng's state is then undefined: reset it)."""
        ext = getattr(eng, "prefix_ext", ".state")
        if not self.has(ids, ext):
            return None
        meta, state = self._files(ids, ext)
        try:
            ok = eng.load_prefix(state, len(ids))
        except Exception as e:  # noqa: BLE001  (a damaged or old file: read the prompt instead)
            print(f"saved prompt state not usable ({type(e).__name__}: {e}); reading the prompt", file=sys.stderr)
            ok = False
        if ok:
            os.utime(meta)  # most recently used
        return ok

    def save(self, eng, ids):
        """Save eng's state (it holds exactly ids). Silent on failure: never a reason to stop."""
        ext = getattr(eng, "prefix_ext", ".state")  # mlx reads and writes safetensors by the file's extension
        if self.has(ids, ext):
            return
        meta, state = self._files(ids, ext)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            need = eng.prefix_bytes(len(ids)) / 1e9 + self.spare_gb
            if shutil.disk_usage(self.root).free / 1e9 < need:
                print(f"prompt state not saved: less than {need:.1f} GB free on the disk", file=sys.stderr)
                return
            tmp = state.with_name(state.stem + ".tmp" + ext)
            eng.save_prefix(tmp, len(ids))
            os.replace(tmp, state)
            meta.write_text(json.dumps(dict(tag=self.tag, ids=list(ids), saved=time.time())))
            print(f"prompt state saved ({len(ids)} tokens): the next session starting with them skips reading them",
                  file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print(f"prompt state not saved ({type(e).__name__}: {e})", file=sys.stderr)
            for f in (meta, state, state.with_name(state.stem + ".tmp" + ext)):
                f.unlink(missing_ok=True)
            return
        self._trim()

    def _trim(self):
        metas = sorted(self.root.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        for m in metas[self.keep:]:
            m.unlink(missing_ok=True)
            for f in self.root.glob(m.stem + ".*"):
                f.unlink(missing_ok=True)
