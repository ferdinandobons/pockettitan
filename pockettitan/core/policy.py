"""The approximate routing rules, shared by every backend (pure Python on host lists; no torch, no mlx).

    now   : [(layer, expert)] the router's top-k for one token at one layer, in router order
    w     : [float] their normalized router weights (same order), edited in place
    tiers : present(key) -> True if resident or already being read; resident(key) -> True if resident

skip rule (skip_tau, E28/E30): a use whose expert is not present and whose weight < tau is dropped (never all k).
substitutes (sub_ranks, E59/E60): dropped slots, heaviest first, go to the best resident experts among the router's
ranks k+1..sub_ranks (spare_ids/spare_w, on the top-k's normalized scale), each with its own weight.
"""


def skip_drop(now, w, present, tau):
    """Slots to drop under the skip rule."""
    drop = [j for j, kk in enumerate(now) if not present(kk) and w[j] < tau]
    if len(drop) == len(now):  # never drop all: keep the heaviest
        drop.remove(max(drop, key=lambda j: w[j]))
    return drop


def substitute(i, now, w, drop, spare_ids, spare_w, resident):
    """Zero the dropped slots and give them to resident spares (in place). -> number of substitutes used."""
    spare = [(e, v) for e, v in zip(spare_ids, spare_w) if resident((i, e)) and (i, e) not in now]
    used = list(zip(sorted(drop, key=lambda j: -w[j]), spare))
    for j in drop:
        w[j] = 0.0
    for j, (e, v) in used:
        now[j], w[j] = (i, e), v
    return len(used)


def renorm(w):
    tot = sum(w)
    return [v / tot for v in w]


def hot(keys, w, theta):
    """Keys whose router weight asks for full precision (None without theta: all of them)."""
    return None if theta is None else {kk for kk, v in zip(keys, w) if v >= theta}
