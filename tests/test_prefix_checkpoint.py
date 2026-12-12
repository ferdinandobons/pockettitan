"""A5 session tests. No model or MLX needed. State includes the actual sequence of prefill lengths."""
import unittest

from pockettitan import generate as g


class Tokens:
    def encode(self, text, **kwargs):
        return [250] if text == "<|im_start|>" else list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode(errors="replace")


class State:
    prefix_checkpoint = True
    size = 1024
    fail = False

    def __init__(self):
        self.reset()

    def reset(self):
        self.cache = []

    reset_all = reset

    def prefill(self, part):
        self.cache.append(tuple(part))
        return self

    def step(self, tok):
        return self.prefill([tok])

    def logits(self, h):
        return h

    def argmax(self):
        return 65 + sum(len(p) ** 2 + sum(p) for p in self.cache) % 26

    def update_cache(self):
        pass

    def snapshot(self):
        return tuple(self.cache)

    def restore(self, snap):
        if self.fail:
            raise OSError("restore")
        self.cache = list(snap)

    def cache_bytes(self, cache, snaps):
        return self.size * len(snaps)

    def park(self):
        cache = self.cache
        self.reset()
        return cache

    def unpark(self, cache):
        self.cache = cache

    def save_prefix(self, *args):
        raise AssertionError("no disk writes in this test")


def session(enabled=True, slots=1):
    eng = State()
    eng.prefix_checkpoint = enabled
    sess = g.Session(eng, Tokens(), 16384, set(), chunk=64)
    sess.slots = slots
    return sess


def run(sess, ids):
    return next(r for kind, r in sess.stream(ids, max_tokens=3, sampling=g.Sampling(0)) if kind == "done")


def anchors(sess):
    return [c["pos"] for c in sess.ckpts if "chunk" in c]


class PrefixCheckpoint(unittest.TestCase):
    a = [1] * 150
    b = [1] * 140 + [2] * 12

    def test_exact_restore_and_no_new_split(self):
        off, on = session(False), session()
        self.assertEqual(run(off, self.a).ids, run(on, self.a).ids)
        self.assertEqual(on.eng.cache, off.eng.cache)
        self.assertEqual((anchors(off), anchors(on)), ([], [128]))
        ref, hit = run(off, self.b), run(on, self.b)
        self.assertEqual((ref.reused_tokens, hit.reused_tokens), (0, 128))
        self.assertEqual(on.eng.cache, off.eng.cache)
        self.assertEqual(hit.ids, ref.ids)
        # Another edit rolls back past the previous suffix, with no accumulation.
        self.assertEqual(run(on, self.a).reused_tokens, 128)
        self.assertEqual(anchors(on), [128])

    def test_repeat_prefers_regular_snapshot_then_edit_uses_anchor(self):
        s = session()
        original = run(s, self.a)
        repeat = run(s, self.a)
        self.assertEqual(repeat.reused_tokens, s._prompt_cut(self.a))
        self.assertEqual(repeat.ids, original.ids)
        edited = run(s, self.b)
        self.assertEqual(edited.reused_tokens, 128)
        self.assertEqual(edited.ids, run(session(False), self.b).ids)

    def test_changed_last_prefix_token_or_chunk_size(self):
        for chunk, b in ((64, [1] * 127 + [2] * 24), (32, self.b)):
            s = session()
            run(s, self.a)
            s.chunk = chunk
            self.assertEqual(run(s, b).reused_tokens, 0)
            self.assertEqual(s.eng.cache[0], tuple(b[:chunk]))

    def test_new_template_cut_inside_original_chunk(self):
        s = session()
        p = self.a[:]
        p[124] = 250  # too far from the original end to be a generation marker
        run(s, p)
        self.assertEqual(anchors(s), [128])
        self.assertEqual(run(s, p[:135]).reused_tokens, 0)
        self.assertEqual(anchors(s), [64])

    def test_extension_keeps_regular_checkpoints(self):
        s = session()
        run(s, self.a)
        for i in range(4):
            prev = s.fed[:]
            self.assertEqual(run(s, prev + [10 + i] * 72).reused_tokens, len(prev))
        self.assertEqual(anchors(s), [128])
        self.assertEqual(len(s.ckpts), g.CKPT_MAX + 1)
        self.assertEqual(run(s, self.b).reused_tokens, 128)

    def test_size_cap(self):
        s = session()
        s.eng.size = g.PREFIX_CHECKPOINT_BYTES + 1
        run(s, self.a)
        self.assertEqual(anchors(s), [])
        self.assertEqual(run(s, self.b).reused_tokens, 0)

    def test_interrupted_suffix_is_rolled_back(self):
        s = session()
        stream = s.stream(self.a, max_tokens=3, sampling=g.Sampling(0))
        for kind, value in stream:
            if kind == "prefill" and value[0] == 149:
                break
        stream.close()
        self.assertEqual(len(s.fed), 149)
        hit = run(s, self.b)
        self.assertEqual(hit.reused_tokens, 128)
        self.assertEqual(hit.ids, run(session(False), self.b).ids)

    def test_prompt_ending_exactly_at_snapshot_still_needs_logits(self):
        s = session()
        run(s, self.a)
        self.assertEqual(run(s, self.a[:128]).reused_tokens, 0)

    def test_engine_failure_drops_snapshots(self):
        s = session()
        run(s, self.a)
        s.eng.fail = True
        with self.assertRaises(OSError):
            run(s, self.b)
        self.assertTrue(s.dirty)
        self.assertEqual(run(s, self.b).reused_tokens, 0)

    def test_parked_state_shares_budget(self):
        s = session(slots=2)
        p = [1] * 1180
        run(s, p)
        self.assertEqual(anchors(s), [1152])
        run(s, [3] * 1137)
        self.assertEqual(anchors(s), [])
        self.assertEqual(run(s, p[:1152] + [4] * 18).reused_tokens, 1152)
        self.assertEqual(anchors(s), [1152])

    def test_disk_boundary_splits_the_original_sequence(self):
        class Store:
            def load(self, eng, ids):
                return None

            def save(self, eng, ids):
                pass

        s = session()
        p = [250] + [4] * 2050 + [250] + [1] * 160
        run(s, p)
        self.assertEqual(anchors(s), [2176])
        s.store = Store()
        self.assertEqual(run(s, p[:-6] + [2] * 8).reused_tokens, 0)
        self.assertEqual(anchors(s), [2048])
