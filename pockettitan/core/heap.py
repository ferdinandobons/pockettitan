"""Lazy-deletion min-heap of (score, key) for the cache policy (no torch). Moved from tiers.py."""
import heapq


class LazyMinHeap:
    """Min-heap of (score, key) with lazy deletion: valid entries are those whose score equals cur[key]."""

    def __init__(self):
        self.h = []

    def push(self, score, key):
        heapq.heappush(self.h, (score, key))

    def pop_min(self, cur, member, protect):
        """Pop the member with the lowest current score not in `protect`; None if there is none."""
        skipped, out = [], None
        while self.h:
            sc, k = heapq.heappop(self.h)
            if not member(k) or cur.get(k) != sc:
                continue  # stale
            if k in protect:
                skipped.append((sc, k))
                continue
            out = k
            break
        for x in skipped:
            heapq.heappush(self.h, x)
        return out

    def peek_min(self, cur, member, protect=()):
        k = self.pop_min(cur, member, protect)
        if k is not None:
            self.push(cur[k], k)
        return k
