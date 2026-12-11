import json, tempfile, unittest
from pathlib import Path
from pockettitan.core import warmstart as ws


class WarmStart(unittest.TestCase):
    def test_roundtrip_merge_order(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            self.assertIsNone(ws.load(p, 2, 4))
            self.assertTrue(ws.save(p, {(1, 3): 9, (0, 0): 1}, 2, 4))
            prof = ws.load(p, 2, 4)
            self.assertAlmostEqual(prof[(1, 3)], 0.9)
            ws.save(p, {(0, 2): 5}, 2, 4)  # past 0.7, new 0.3
            prof = ws.load(p, 2, 4)
            self.assertAlmostEqual(prof[(1, 3)], 0.63)
            self.assertAlmostEqual(prof[(0, 2)], 0.3)
            self.assertEqual(ws.order(prof, 2, 4, 4), [(1, 3), (0, 2), (0, 0), (1, 0)])
            self.assertIsNone(ws.load(p, 3, 4))  # other model shape: ignored

    def test_cold_order_is_the_even_spread(self):
        self.assertEqual(ws.order(None, 2, 3, 4), [(0, 0), (1, 0), (0, 1), (1, 1)])

    def test_off(self):
        import os
        os.environ["POCKETTITAN_PROFILE"] = "0"
        try:
            self.assertIsNone(ws.profile_path("x/model"))
        finally:
            del os.environ["POCKETTITAN_PROFILE"]


if __name__ == "__main__":
    unittest.main()
