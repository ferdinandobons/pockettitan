"""Online feedback for one-layer-ahead reads. Never filters demand or changes routing."""


class PrefetchHistory:
    """Track only guesses that would actually trigger a read, including deferred ones.

    With h confirmations out of n attempts, prefetch when (h + 1)/(n + 2) >= 1/5.
    The integer score 3 + 5h - n costs one comparison and one update per guess.
    Scores are private to the engine. A pending group lasts only until the next layer.
    """

    @staticmethod
    def counters():
        return dict(prefetch_history_candidates=0, prefetch_history_confirmed=0,
                    prefetch_history_deferred=0, prefetch_history_deferred_used=0,
                    prefetch_history_deferred_bytes=0, prefetch_history_deferred_used_bytes=0)

    def __init__(self, experts, layer_bytes):
        self.experts = experts
        self.layer_bytes = layer_bytes
        self.reset()

    def reset(self):
        self.scores = [[3] * self.experts for _ in self.layer_bytes]
        self.pending = []

    def defer(self, key):
        layer, expert = key
        delayed = self.scores[layer][expert] < 0
        self.pending.append((key, delayed))
        return delayed

    def observe(self, layer, need, stats):
        """Learn from the actual route, independently of I/O completion or cancellation.

        Byte counters describe whole candidate reads, not measured physical savings.
        Discard an unfinished group if the previous forward was interrupted.
        """
        pending = self.pending
        if not pending:
            return
        first_key, _ = pending[0]
        if first_key[0] != layer:
            pending.clear()
            return
        scores = self.scores[layer]
        confirmed = deferred = used = 0
        for key, delayed in pending:
            hit = key in need
            scores[key[1]] += 4 if hit else -1
            confirmed += hit
            if delayed:
                deferred += 1
                used += hit
        stats["prefetch_history_candidates"] += len(pending)
        stats["prefetch_history_confirmed"] += confirmed
        if deferred:
            size = self.layer_bytes[layer]
            stats["prefetch_history_deferred"] += deferred
            stats["prefetch_history_deferred_used"] += used
            stats["prefetch_history_deferred_bytes"] += size * deferred
            stats["prefetch_history_deferred_used_bytes"] += size * used
        pending.clear()
