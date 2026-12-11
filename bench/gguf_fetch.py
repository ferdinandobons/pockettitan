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
import sys
import time
import urllib.request
from pathlib import Path

CHUNK = 64 << 20


def fetch(url, start, end, f):
    """Bytes [start, end) of url written at the same offset of the open file f."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": "pockettitan"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError(f"no range support: HTTP {r.status}")
        pos = start
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            os.pwrite(f, b, pos)
            pos += len(b)
    if pos != end:
        raise RuntimeError(f"short read {start}-{end}: got to {pos}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("fname")
    p.add_argument("dest")
    p.add_argument("--tensors", default=r"_exps\.weight$")
    p.add_argument("--header_mb", type=int, default=64)
    a = p.parse_args()
    url = f"https://huggingface.co/{a.repo}/resolve/main/{a.fname}"
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / a.fname
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "pockettitan"})
    size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])
    state_p = Path(str(path) + ".ranges.json")
    done = set(tuple(x) for x in json.loads(state_p.read_text())) if state_p.exists() else set()
    f = os.open(path, os.O_RDWR | os.O_CREAT)
    os.ftruncate(f, size) if os.fstat(f).st_size != size else None
    head = (0, a.header_mb << 20)
    if head not in done:
        fetch(url, *head, f)
        done.add(head)
        state_p.write_text(json.dumps(sorted(done)))
    import gguf
    r = gguf.GGUFReader(str(path))
    want = [t for t in r.tensors if re.search(a.tensors, t.name)]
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
        state_p.write_text(json.dumps(sorted(done)))
        print(f"  {got / 1e9:.2f} GB ({got / 1e6 / (time.time() - t0):.0f} MB/s)", flush=True)
    os.close(f)
    print("done", path)


if __name__ == "__main__":
    main()
