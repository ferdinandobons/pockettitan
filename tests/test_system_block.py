"""Whole-block disk reuse for Qwen4's two leading system messages, without MLX."""
import unittest

from pockettitan import generate as g
from pockettitan.promptstore import system_block
from tests.test_prefix_checkpoint import State, Tokens, run


class Template(Tokens):
    def encode(self, text, **kwargs):
        return {"<|im_start|>system\n": [250, 1], "<|im_end|>\n": [249, 4],
                "<|im_start|>user\n": [250, 2]}.get(text, super().encode(text))


class MemoryStore:
    def __init__(self):
        self.saved = {}

    def load(self, eng, ids):
        if tuple(ids) in self.saved:
            eng.restore(self.saved[tuple(ids)])
            return True

    def save(self, eng, ids):
        self.saved[tuple(ids)] = eng.snapshot()


def make(store=None, enabled=True):
    eng = State()
    eng.system_block = enabled
    eng.prefix_checkpoint = False
    eng.prefill_chunk = 1024
    s = g.Session(eng, Template(), 16384, set(), chunk=1024, store=store)
    s.slots = 1
    return s


class SystemBlockTests(unittest.TestCase):
    system = [250, 1, 3, 249, 4]
    doc = [250, 1] + [5] * 2300 + [249, 4]
    question = [250, 2, 6, 249, 4, 250, 3, 7]
    prompt = system + doc + question

    def test_restart_and_changed_question(self):
        store = MemoryStore()
        a = make(store)
        run(a, self.prompt)
        self.assertEqual(list(store.saved), [tuple(self.prompt[:2048])])
        b = self.prompt[:]
        b[-6] += 1
        warm, cold = make(store), make()
        hit, ref = run(warm, b), run(cold, b)
        self.assertEqual(hit.reused_tokens, 2048)
        self.assertEqual(hit.ids, ref.ids)
        self.assertEqual(warm.eng.cache, cold.eng.cache)

    def test_changed_inside_block(self):
        store = MemoryStore()
        run(make(store), self.prompt)
        changed = self.prompt[:]
        changed[2047] += 1
        self.assertEqual(run(make(store), changed).reused_tokens, 0)

    def test_ram_and_disk_keep_the_same_complete_block(self):
        store = MemoryStore()
        s = make(store)
        s.prefix_checkpoint = True
        run(s, self.prompt)
        self.assertEqual([c["pos"] for c in s.ckpts if "chunk" in c], [2048])
        store.saved.clear()  # only the in-memory snapshot can supply this hit
        changed = self.prompt[:]
        changed[-6] += 1
        cold = make()
        hit, ref = run(s, changed), run(cold, changed)
        self.assertEqual(hit.reused_tokens, 2048)
        self.assertEqual(hit.ids, ref.ids)
        self.assertEqual(s.eng.cache, cold.eng.cache)

    def test_off_or_different_chunk(self):
        store = MemoryStore()
        run(make(store, False), self.prompt)
        other = make(store)
        other.chunk = 2048
        run(other, self.prompt)
        self.assertFalse(store.saved)

    def test_no_user_message_saved_as_system(self):
        for p in (self.system + [250, 2] + self.doc[2:] + self.question,
                  self.system + self.doc + [250, 3],
                  self.system + self.doc[:-2] + self.question,
                  self.system + self.doc[:500] + [249, 4] + self.question):
            self.assertIsNone(system_block(p, 250, [250, 1], [249, 4], [250, 2], 1024))
