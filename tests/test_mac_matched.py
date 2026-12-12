import unittest

from bench.mac_matched import checkpoints, compare


class MatchedTests(unittest.TestCase):
    def test_compare_on_common_prefix(self):
        marks = [(10 + i / 4, 250 + i * 1000000, 2 + i) for i in range(257)]
        ids = list(range(400))
        short = checkpoints(ids, marks[:150])
        long = checkpoints(ids, marks)
        long["points"][-1]["read_bytes"] *= 2
        self.assertEqual(compare([short, long]), [dict(steps=128, tok_s=4, mb_per_token=1)] * 2)
        with self.assertRaises(ValueError):
            compare([short, checkpoints(ids[::-1], marks)])

    def test_incomplete(self):
        for marks in ([], [(1, 0, 2)], [(1, 0, 2), (2, 1, 4)], [(1, 0, 2), (1, 1, 3)]):
            with self.assertRaises(ValueError):
                checkpoints(list(range(80)), marks, stride=1)
