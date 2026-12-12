"""One-step prefetch feedback, without model files or a compute backend."""
import unittest

from pockettitan.core.prefetch_history import PrefetchHistory


class PrefetchHistoryTests(unittest.TestCase):
    def setUp(self):
        self.history = PrefetchHistory(4, [100, 200, 300])
        self.stats = self.history.counters()

    def step(self, key, confirmed):
        deferred = self.history.defer(key)
        self.history.observe(key[0], {key} if confirmed else set(), self.stats)
        return deferred

    def test_strict_threshold_and_recovery_even_from_deferred(self):
        key = (1, 0)
        # With three misses the smoothed rate is exactly 20%. Still prefetch.
        for _ in range(4):
            self.assertFalse(self.step(key, False))
        self.assertTrue(self.step(key, False))
        self.assertTrue(self.step(key, True))
        self.assertFalse(self.step(key, True))
        self.assertEqual(self.stats, dict(
            prefetch_history_candidates=7, prefetch_history_confirmed=2,
            prefetch_history_deferred=2, prefetch_history_deferred_used=1,
            prefetch_history_deferred_bytes=400, prefetch_history_deferred_used_bytes=200,
        ))

    def test_independent_scores_and_byte_sizes(self):
        for key in [(1, 0), (1, 1), (2, 1)]:
            for _ in range(4):
                self.assertFalse(self.step(key, False))
        need = {(1, 1), (1, 2), (1, 3)}
        self.assertTrue(self.history.defer((1, 0)))
        self.assertTrue(self.history.defer((1, 1)))
        self.assertFalse(self.history.defer((1, 2)))
        self.history.observe(1, need, self.stats)
        self.assertEqual(need, {(1, 1), (1, 2), (1, 3)})
        self.assertTrue(self.step((2, 1), True))
        self.assertFalse(self.step((2, 0), True))
        self.assertEqual(self.stats["prefetch_history_deferred_bytes"], 700)
        self.assertEqual(self.stats["prefetch_history_deferred_used_bytes"], 500)
        self.assertEqual(self.stats["prefetch_history_confirmed"], 4)

    def test_matches_smoothed_fraction_using_only_past_events(self):
        key = (2, 3)
        hits = 0
        for n, actual in enumerate([False] * 16 + [True, False, False, True, False] * 10):
            self.assertEqual(self.step(key, actual), (hits + 1) / (n + 2) < 0.2)
            hits += actual

    def test_reset_forgets_scores_and_unresolved_guesses(self):
        for _ in range(4):
            self.step((1, 3), False)
        self.assertTrue(self.history.defer((1, 3)))
        self.history.reset()
        stats = self.history.counters()
        self.history.observe(1, {(1, 3)}, stats)
        self.assertEqual(stats, self.history.counters())
        self.assertFalse(self.step((1, 3), False))

    def test_failed_forward_does_not_train_next_token(self):
        self.history.defer((2, 1))
        self.history.observe(0, set(), self.stats)
        self.history.observe(2, {(2, 1)}, self.stats)
        self.assertEqual(self.stats, self.history.counters())


if __name__ == "__main__":
    unittest.main()
