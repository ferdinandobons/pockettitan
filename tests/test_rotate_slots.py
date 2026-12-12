"""Recycling may drop idle buffers only, preserving size and byte accounting."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    from pockettitan import fast_mlx as fm
except ImportError:
    fm = None


class Buffer:
    def __init__(self, n):
        self.n = n


@unittest.skipIf(fm is None, "needs MLX")
class Rotation(unittest.TestCase):
    def setUp(self):
        self.e = SimpleNamespace(zc=True, slab=None, exact_slots=True, slot_pool=False, free_order=[], slot_next=None, slot_distances=None,
                                 free_slots={}, free_bytes=0, free_cap=16, _wait_tail=Mock(),
                                 src=SimpleNamespace(nbytes=lambda key: key),
                                 stats=dict(slot_new=0, slot_reused=0, slot_rotated=0))

    def put(self, n):
        slot = Buffer(n)
        fm.MacEngine._recycle(self.e, slot)
        self.check_pool()
        return slot

    def check_pool(self):
        pool = [slot for group in self.e.free_slots.values() for slot in group]
        self.assertEqual(self.e.free_bytes, sum(z.n for z in pool))
        self.assertLessEqual(self.e.free_bytes, self.e.free_cap)
        if self.e.free_order is not None:
            self.assertCountEqual(pool, self.e.free_order)
            self.assertEqual(len(pool), len(set(pool)))

    def test_exact_take_newest_drop_oldest_different(self):
        a, b, c = self.put(5), self.put(6), self.put(5)
        self.assertIs(fm.MacEngine._buf(self.e, 5), c)
        self.check_pool()
        d = self.put(6)
        self.assertEqual(self.e.free_order, [b, d])
        self.assertEqual(self.e.stats["slot_rotated"], 1)
        self.assertEqual(self.e._wait_tail.call_count, 4)
        with patch.object(fm, "ZSlot", Buffer):
            self.assertIsNot(fm.MacEngine._buf(self.e, 5), a)
        self.check_pool()

    def test_multi_eviction_and_oversize(self):
        for size in (3, 4, 9):
            self.put(size)
        large = self.put(14)
        self.put(17)
        self.put(14)
        self.assertEqual(self.e.free_order, [large])
        self.assertEqual(self.e.stats["slot_rotated"], 3)

    def test_distance_honors_current_layer_and_rejects_far_sizes(self):
        self.e.free_order = None
        self.e.stats["slot_distance_drops"] = 0
        self.e.slot_distances = [{5: 0, 6: 1, 8: 8}, {8: 0, 5: 1, 6: 8}]
        self.e.slot_next = self.e.slot_distances[0]
        self.e.src.nbytes = lambda key: key[1]
        a, b = self.put(5), self.put(6)
        self.put(8)
        self.assertEqual(self.e.free_bytes, 11)
        self.assertIs(fm.MacEngine._buf(self.e, (1, 5)), a)
        self.put(5)
        c = self.put(8)
        self.assertEqual(self.e.stats["slot_distance_drops"], 1)
        self.assertNotIn(b, self.e.free_slots[6])
        self.assertIs(fm.MacEngine._buf(self.e, (1, 8)), c)
        self.check_pool()

    def test_disabled(self):
        self.e.free_order = None
        a = self.put(10)
        self.put(8)
        self.assertEqual(self.e.free_slots, {10: [a]})
        self.assertEqual(self.e.stats["slot_rotated"], 0)
