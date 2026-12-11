"""LFU with exponential decay, the cache policy of every backend (no torch, no mlx).

Each use adds g**t to the expert's score (g = 1/decay, t = tokens so far): the ordering equals decaying every score
by `decay` per token, without a per-token loop. Eviction pops the lowest current score from a lazy min-heap.
Same arithmetic as pockettitan/fast.py update_cache (overflow rescale, stale-entry rebuild).
"""
from pockettitan.core.heap import LazyMinHeap


class LfuScores:
    def __init__(self, decay=0.98):
        self.g, self.t, self.score, self.heap = 1.0 / decay, 0, {}, LazyMinHeap()

    def tick(self, resident):
        """One token has passed. `resident`: the keys currently cached (for a rebuild)."""
        self.t += 1
        if self.g ** self.t > 1e150:  # would overflow: rescale every score, order unchanged
            inc = self.g ** self.t
            self.score = {k: v / inc for k, v in self.score.items()}
            self.t = 0
            self.rebuild(resident)
        elif len(self.heap.h) > 4 * max(1, len(resident)) + 10_000:
            self.rebuild(resident)

    def use(self, key, cached):
        """Count one use of `key`; `cached`: is it in the cache now (then it goes in the eviction heap)."""
        self.score[key] = self.score.get(key, 0.0) + self.g ** self.t
        if cached:
            self.heap.push(self.score[key], key)

    def added(self, key):
        """`key` entered the cache: make it evictable with its current score."""
        self.heap.push(self.score.get(key, 0.0), key)

    def victim(self, member, protect):
        """The cached key with the lowest score, not in `protect` (None if there is none)."""
        return self.heap.pop_min(_Default(self.score), member, protect)

    def rebuild(self, resident):
        self.heap = LazyMinHeap()
        for k in resident:
            self.heap.push(self.score.get(k, 0.0), k)


class _Default(dict):
    """score.get with 0.0 for keys never used (pushed with score 0.0 by added())."""

    def __init__(self, d):
        super().__init__()
        self.d = d

    def get(self, k, default=None):
        return self.d.get(k, 0.0)
