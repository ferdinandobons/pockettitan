"""Download only some tensors of a GGUF on Hugging Face into a sparse local file of the full size (HTTP ranges).

python bench/gguf_fetch.py ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    ../models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-partial --tensors '_exps\\.weight$'
First the header (it is read with gguf-py from the sparse file); then each tensor matching --tensors, in 64 MB ranges.
Resumable: finished ranges are listed in <file>.ranges.json. The file has the original size and offsets, so
gguf.GGUFReader and the engine read it as the real file; unfetched regions read as zeros (never used).
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
import tempfile
import urllib.request
from pathlib import Path

CHUNK = 64 << 20


def fetch(url, start, end, f):
    """Bytes [start, end) of url written at the same offset of the open file f."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": "pockettitan"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError(f"no range support: HTTP {r.status}")
        content_range = r.headers.get("Content-Range", "")
        if not content_range.startswith(f"bytes {start}-{end - 1}/"):
            raise RuntimeError(f"unexpected Content-Range: {content_range}")
        pos = start
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            if pos + len(b) > end or os.pwrite(f, b, pos) != len(b):
                raise RuntimeError(f"incomplete or oversized range {start}-{end}")
            pos += len(b)
    if pos != end:
        raise RuntimeError(f"short read {start}-{end}: got to {pos}")


def save_ranges(path, done):
    """Publish a complete manifest only after writing it in the same directory."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        json.dump(sorted(done), temp)
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("fname")
    p.add_argument("dest")
    p.add_argument("--tensors", default=r"_exps\.weight$")
    p.add_argument("--header_mb", type=int, default=64)
    p.add_argument("--reserve-gb", type=int, default=0)
    a = p.parse_args()

    def ensure_space(count):
        if a.reserve_gb and shutil.disk_usage(path.parent).free < count + a.reserve_gb * 10**9:
            sys.exit(f"Not enough free space to keep {a.reserve_gb} GB available. Free space and resume.")

    url = f"https://huggingface.co/{a.repo}/resolve/main/{a.fname}"
    dest = Path(a.dest)
    path = dest / a.fname
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "pockettitan"})
    with urllib.request.urlopen(req, timeout=60) as response:
        size = int(response.headers["Content-Length"])
    if size <= 0 or a.header_mb < 1:
        sys.exit("invalid file or header size")
    state_p = Path(str(path) + ".ranges.json")
    if path.exists() and not state_p.exists():
        sys.exit(f"{path} already exists without a download manifest. Choose an empty destination.")
    if not path.exists() or path.stat().st_size != size:
        if path.exists() and path.stat().st_size:
            sys.exit("Remote file size changed. Choose an empty destination.")
        save_ranges(state_p, set())
    try:
        done = {tuple(x) for x in json.loads(state_p.read_text())}
        if not all(type(a) is int and type(b) is int and 0 <= a < b <= size for a, b in done):
            raise ValueError
    except (ValueError, TypeError):
        sys.exit(f"Invalid download manifest {state_p}. Restore a backup or use an empty destination.")
    f = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        if os.fstat(f).st_size != size:
            os.ftruncate(f, size)
        head = (0, min(size, a.header_mb << 20))
        if head not in done:
            ensure_space(head[1])
            fetch(url, *head, f)
            done.add(head)
            save_ranges(state_p, done)
        import gguf
        r = gguf.GGUFReader(str(path))
        want = [t for t in r.tensors if re.search(a.tensors, t.name)]
        if not want:
            sys.exit(f"No tensors matched {a.tensors}. Check the file and tensor pattern.")
        ranges = []
        for t in want:
            s, e = int(t.data_offset), int(t.data_offset) + int(t.n_bytes)
            ranges += [(x, min(x + CHUNK, e)) for x in range(s, e, CHUNK)]
        todo = [x for x in ranges if x not in done]
        total = sum(e - s for s, e in ranges)
        print(f"{len(want)} tensors, {total / 1e9:.2f} GB; {len(todo)} of {len(ranges)} ranges to fetch", flush=True)
        t0, got = time.time(), 0
        for s, e in todo:
            for attempt in range(5):
                ensure_space(e - s)
                try:
                    fetch(url, s, e, f)
                    break
                except Exception as ex:  # noqa: BLE001  network hiccup: retry the range
                    print(f"  retry {s}: {ex}", flush=True)
                    time.sleep(5 * (attempt + 1))
            else:
                sys.exit(f"failed range {s}-{e}")
            done.add((s, e))
            got += e - s
            save_ranges(state_p, done)
            print(f"  {got / 1e9:.2f} GB ({got / 1e6 / (time.time() - t0):.0f} MB/s)", flush=True)
    finally:
        os.close(f)
    print("done", path)


if __name__ == "__main__":
    main()
