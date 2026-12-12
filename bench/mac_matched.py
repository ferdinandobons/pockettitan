"""Compare the same forced tokens across timed runs. No extra work in the decode loop."""
import hashlib
import json


def checkpoints(ids, marks, stride=128):
    """Offsets are relative to the first completed step, excluding startup in every arm."""
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    if not marks or marks[0][2] != 2 or marks[-1][2] != len(marks) + 1 or len(marks) + 1 > len(ids) - 64:
        raise ValueError("Incomplete or inconsistent forced sequence")
    t0, b0, _ = marks[0]
    points = []
    for i in range(stride, len(marks), stride):
        t, b, count = marks[i]
        if t <= t0 or b < b0 or count != i + 2:
            raise ValueError("Inconsistent decode counters")
        points.append(dict(steps=i, seconds=round(t - t0, 6), read_bytes=b - b0))
    if not points:
        raise ValueError("No complete token interval")
    return dict(ids_sha256=digest, points=points)


def compare(runs):
    """Return one rate per arm, cutting every run at the last shared checkpoint."""
    if len(runs) < 2 or len({r["ids_sha256"] for r in runs}) != 1:
        raise ValueError("Expected multiple runs of the same text")
    index = [{p["steps"]: p for p in r["points"]} for r in runs]
    steps = max(set.intersection(*(set(d) for d in index)))
    return [dict(steps=steps, tok_s=round(steps / d[steps]["seconds"], 4),
                 mb_per_token=round(d[steps]["read_bytes"] / steps / 1e6, 3)) for d in index]
