"""Look ahead in a known sequence of layer sizes without predicting routing."""
import unittest
from pockettitan.core.slot_distance import distances, make_room, victim


class SlotDistance(unittest.TestCase):
    def test_distance_wrap_and_repeats(self):
        rows = distances([5, 5, 3, 5, 6])
        self.assertEqual(rows[0], {5: 0, 3: 1, 6: 3})
        self.assertEqual(rows[1], rows[0])
        self.assertEqual(rows[4], {6: 0, 5: 1, 3: 2})
        self.assertEqual(distances([5, 5]), [{5: 0}, {5: 0}])

    def test_reject_distant_or_duplicate(self):
        position = {10: 0, 11: 1, 12: 4, 13: 5}
        pool = {10: [1], 11: [1], 12: [1], 13: []}
        self.assertEqual(victim(pool, 13, position), 13)
        self.assertEqual(victim(pool, 11, position), 12)
        pool[11].append(2)
        self.assertEqual(victim(pool, 11, position), 11)
        self.assertEqual(victim({10: [1]}, 10, position), 10)

    def test_partial_eviction_rolled_back(self):
        pool = {5: ["a"], 6: ["b"], 4: ["c"]}
        order = {5: 0, 6: 1, 8: 2, 4: 3}
        self.assertEqual(make_room(pool, 8, order, 7), (0, 0))
        self.assertEqual(pool, {5: ["a"], 6: ["b"], 4: ["c"]})

    def test_multiple_drops_or_original_order(self):
        pool = {4: ["a", "b"], 3: ["c"]}
        order = {4: 5, 3: 0, 10: 1}
        self.assertEqual(make_room(pool, 10, order, 9), (0, 0))
        self.assertEqual(pool[4], ["a", "b"])
        self.assertEqual(make_room(pool, 10, order, 7), (8, 2))
        self.assertEqual(pool, {4: [], 3: ["c"]})
