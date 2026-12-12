"""Group 1 bugs of the v11 code review in the expert engine (docs/briefs/code_review_v11_decision.md): B1 (a failed
multi-part read let its buffer go while a part still wrote), B2 (settle asked done() twice: a dropped read could leak
its slot), B3 (a failed prefetch raised in settle and killed the token), B8 (generate's limits). No model is loaded."""
import time
import types
import unittest
from concurrent.futures import Future, ThreadPoolExecutor

from pockettitan import fast_mlx
from pockettitan.gguf_experts import MultiFuture


class FakeFut:
    """done() answers from a list (then True); exception() returns err."""

    def __init__(self, dones=(), err=None):
        self.dones, self.err = list(dones), err

    def done(self):
        return self.dones.pop(0) if self.dones else True

    def exception(self):
        return self.err


def stub_engine():
    e = types.SimpleNamespace(dying=[], inflight={}, prefetched=set(), low=set(), stale=set(), rtrace=None, _rev={},
                              stats={"read_failed": 0}, recycled=[], put=[])
    e._recycle_or_free = e.recycled.append
    e._put = lambda key, x, keep: e.put.append(key)
    e._expert = lambda b, key: b
    e._free = lambda b: None
    return e


class B1MultiPartRead(unittest.TestCase):
    def test_exception_waits_for_every_part(self):
        with ThreadPoolExecutor(3) as ex:
            ended = []

            def fail():
                raise OSError("disk read failed")

            def slow():
                time.sleep(0.3)
                ended.append(1)
            mf = MultiFuture([ex.submit(fail), ex.submit(slow), ex.submit(lambda: None)])
            self.assertIsInstance(mf.exception(), OSError)
            self.assertEqual(ended, [1])  # the slow part had ended before the failure was reported

    def test_result_waits_for_every_part(self):
        with ThreadPoolExecutor(2) as ex:
            ended = []

            def slow():
                time.sleep(0.3)
                ended.append(1)
            mf = MultiFuture([ex.submit(lambda: 1 / 0), ex.submit(slow)])
            with self.assertRaises(ZeroDivisionError):
                mf.result()
            self.assertEqual(ended, [1])

    def test_cancelled_part_reported(self):
        f = Future()
        f.cancel()
        done = Future()
        done.set_result(None)
        self.assertIsNotNone(MultiFuture([done, f]).exception())


class B2Settle(unittest.TestCase):
    def test_dying_read_not_lost_when_it_ends_between_two_asks(self):
        e = stub_engine()
        e.dying = [(FakeFut([False, True]), "slot")]  # not done at the first ask, done at the second
        fast_mlx.MacEngine.settle(e)
        self.assertTrue(e.recycled == ["slot"] or [b for _, b in e.dying] == ["slot"], (e.recycled, e.dying))


class B3FailedPrefetch(unittest.TestCase):
    def test_failed_read_does_not_raise_and_frees_its_buffer(self):
        e = stub_engine()
        e.inflight = {(3, 7): (FakeFut(err=OSError("EIO")), "buf"), (3, 8): (FakeFut(), "ok")}
        e.prefetched = {(3, 7)}
        fast_mlx.MacEngine.settle(e)
        self.assertEqual(e.recycled, ["buf"])
        self.assertEqual(e.put, [(3, 8)])
        self.assertNotIn((3, 7), e.inflight)
        self.assertNotIn((3, 7), e.prefetched)
        self.assertEqual(e.stats["read_failed"], 1)

    def test_failed_read_leaves_probation_and_closes_its_trace_event(self):
        e = stub_engine()
        ev = [3, 7, 0, 1, 0, 0, 10, 1, 0, 0]
        e.inflight, e.stale, e.rtrace, e._rev = {(3, 7): (FakeFut(err=OSError("EIO")), "buf")}, {(3, 7)}, [ev], {(3, 7): ev}
        fast_mlx.MacEngine.settle(e)
        self.assertEqual((e.stale, e._rev, ev[8], e.recycled), (set(), {}, 1, ["buf"]))


class B1BufferHeldByParts(unittest.TestCase):
    def test_parts_queued_again_keep_the_buffer(self):
        made = []

        def again(j, now=False):
            made.append(Future())
            return made[-1]
        a, b = Future(), Future()
        a.buf = b.buf = "buf"
        mf = MultiFuture([a, b], again)
        self.assertEqual(mf.promote(), 2)
        self.assertEqual([f.buf for f in mf.futs], ["buf", "buf"])
        self.assertTrue(all(f in made for f in mf.futs))


class B8GenerateLimits(unittest.TestCase):
    def setUp(self):
        self.e = types.SimpleNamespace(tok=types.SimpleNamespace(encode=lambda p: [1, 2, 3]))
        self.e.forward = lambda *a, **k: self.fail("forward must not run")

    def test_zero_tokens(self):
        with self.assertRaises(ValueError):
            fast_mlx.MacEngine.generate(self.e, "hi", 0, chat=False)

    def test_empty_forced(self):
        with self.assertRaises(ValueError):
            fast_mlx.MacEngine.generate(self.e, "hi", 4, chat=False, forced=[])


if __name__ == "__main__":
    unittest.main()
