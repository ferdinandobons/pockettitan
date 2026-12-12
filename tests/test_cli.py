"""CLI, generation and server tests with a fake engine: no GPU, no model, no torch.

python -m unittest tests.test_cli        (or pytest tests/test_cli.py)
"""
import argparse
import contextlib
import base64
import http.client
import io
import itertools
import importlib.util
import json
import math
import os
import signal
import socket
import subprocess
import sys
import shutil
import tempfile
import threading
import time
import types
import unittest
from pockettitan import promptstore
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["POCKETTITAN_MONITOR"] = "0"  # tests never start a real dashboard process
from pockettitan import autoconfig as ac  # noqa: E402
from pockettitan import agentapi, cli  # noqa: E402
from pockettitan import generate as g  # noqa: E402

EOS, END = 256, 257  # byte-level vocabulary plus two special tokens


class FakeTok:
    """Bytes as tokens; chat format <role>:<content><END>."""
    eos_token_id = EOS

    def apply_chat_template(self, messages, add_generation_prompt=True, tools=None):
        out = list(("tools:" + ",".join(t["function"]["name"] for t in tools)).encode()) + [EOS] if tools else []
        for m in messages:
            if m.get("tool_calls"):
                m = dict(m, content=m["content"] + "".join(json.dumps(c["function"]) for c in m["tool_calls"]))
            if m["content"] == "BAD":
                raise ValueError("template says no")
            out += list(f"{m['role']}:{m['content']}".encode()) + [EOS]
        return {"input_ids": out + (list(b"assistant:") if add_generation_prompt else [])}  # a mapping, like transformers 5

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i for i in ids if i < 256).decode("utf-8", "replace")

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


class FakeEngine:
    """Answers with `reply`, then EOS. Checks that it is always called from one thread at a time."""

    def __init__(self, reply="hello", delay=0.0):
        self.reply, self.delay = (list(reply.encode()) if isinstance(reply, str) else list(reply)), delay
        self.calls, self.state = [], []
        self.fail_at, self.closed, self.busy, self.threads = None, False, False, set()
        self.n = 0

    def _enter(self, name, ids):
        assert not self.busy, "concurrent engine calls"
        self.busy = True
        self.threads.add(threading.get_ident())
        try:
            time.sleep(self.delay)
            self.calls.append((name, list(ids)))
            if self.fail_at is not None and name == "step":
                self.fail_at -= 1
                if self.fail_at < 0:
                    self.fail_at = None
                    raise OSError("disk read failed")
            self.state += ids
        finally:
            self.busy = False

    def reset(self):
        self.calls.append(("reset", []))
        self.state = []

    def reset_all(self):
        self.calls.append(("reset_all", []))
        self.state = []

    def prefill(self, ids):
        self._enter("prefill", ids)
        self.n = 0
        return None

    def step(self, t):
        self._enter("step", [t])
        self.n += 1
        return None

    def logits(self, h):
        v = np.zeros(300, dtype=np.float32)
        v[self.reply[self.n] if self.n < len(self.reply) else EOS] = 50.0
        return v

    def update_cache(self):
        pass

    def close(self):
        self.closed = True

    def names(self):
        return [c[0] for c in self.calls]


def session(reply="hello", max_ctx=512, chunk=4, delay=0.0):
    return g.Session(FakeEngine(reply, delay), FakeTok(), max_ctx, {EOS}, chunk=chunk, model_id="fake")


def collect(sess, ids, **k):
    ev = list(sess.stream(ids, **k))
    return "".join(v for kind, v in ev if kind == "text"), ev[-1][1]


THINK, UNTHINK = 258, 259


class ThinkTok(FakeTok):
    """FakeTok plus <think>/</think> tokens; the prompt ends inside <think> unless enable_thinking is false."""

    def apply_chat_template(self, messages, add_generation_prompt=True, enable_thinking=True, **_):
        out = super().apply_chat_template(messages, add_generation_prompt)["input_ids"]
        return out + ([THINK] if enable_thinking else [THINK, UNTHINK]) if add_generation_prompt else out

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            for word, t in (("<think>", THINK), ("</think>", UNTHINK)):
                if text.startswith(word, i):
                    out.append(t)
                    i += len(word)
                    break
            else:
                out += list(text[i].encode())
                i += 1
        return out


def think_session(reply, **k):
    return g.Session(FakeEngine(reply), ThinkTok(), 4096, {EOS}, chunk=64, model_id="fake", **k)


def args(*argv):
    return cli.build_parser().parse_args(list(argv))


class Generation(unittest.TestCase):
    def test_stops_at_eos_and_counts(self):
        s = session("hello")
        text, r = collect(s, [1, 2, 3, 4, 5])
        self.assertEqual((text, r.finish_reason, r.prompt_tokens, r.completion_tokens), ("hello", "stop", 5, 5))
        self.assertEqual([len(c[1]) for c in s.eng.calls if c[0] == "prefill"], [4, 1])

    def test_max_tokens(self):
        text, r = collect(session("hello"), [1], max_tokens=3)
        self.assertEqual((text, r.finish_reason), ("hel", "length"))

    def test_context_limits(self):
        s = session("x" * 999, max_ctx=20)
        for n, m in ((20, None), (25, None)):
            with self.assertRaises(g.ContextOverflow):
                next(s.stream([1] * n, m))
        self.assertEqual(len(collect(s, [1] * 10, max_tokens=11)[0]), 10)  # max_tokens beyond the context: cut
        text, r = collect(s, [1] * 15)
        self.assertEqual((len(text), r.finish_reason), (5, "length"))
        self.assertLessEqual(len(s.eng.state), 20)
        self.assertEqual(len(collect(s, [2] * 15, max_tokens=5)[0]), 5)

    def test_multibyte_text_is_not_split(self):
        ev = [v for k, v in session("aé€😀b").stream([1]) if k == "text"]
        self.assertEqual("".join(ev), "aé€😀b")
        self.assertFalse(any("�" in e for e in ev))

    def test_truncated_multibyte_is_flushed(self):
        self.assertEqual(collect(session("a€"), [1], max_tokens=2)[0], "a�")

    def test_stop_strings(self):
        s = session("one STOP two")
        ev = [v for k, v in s.stream([1], stop=["STOP"]) if k == "text"]
        self.assertEqual("".join(ev), "one ")
        self.assertEqual(collect(session("one STO two"), [1], stop=["STOP"])[0], "one STO two")
        self.assertEqual(collect(session("ends ST"), [1], stop=["STOP"])[0], "ends ST")

    def test_next_turn_reuses_state(self):
        s = session("hi")
        msgs = [dict(role="user", content="q1")]
        text, r1 = collect(s, s.encode(msgs))
        self.assertEqual(r1.reused_tokens, 0)
        msgs += [dict(role="assistant", content=text), dict(role="user", content="q2")]
        ids = s.encode(msgs)
        s.eng.calls.clear()
        _, r2 = collect(s, ids)
        self.assertEqual(r2.reused_tokens, r1.prompt_tokens + r1.completion_tokens)
        self.assertNotIn("reset", s.eng.names())
        self.assertEqual(s.eng.state[:len(ids)], ids)

    def test_different_or_same_prompt_starts_over(self):
        s = session("hi")
        collect(s, [1, 2, 3])
        for ids in ([1, 2, 9, 9, 9, 9], [1, 2, 3]):
            s.eng.calls.clear()
            self.assertEqual(collect(s, ids)[1].reused_tokens, 0)
            self.assertIn("reset", s.eng.names())
            self.assertEqual(s.eng.state[:len(ids)], ids)

    def test_rewind_to_common_prefix(self):
        s = session("hi")

        def rewind(n):
            s.eng.calls.append(("rewind", [n]))
            del s.eng.state[n:]
        s.rewind = rewind
        collect(s, [1, 2, 3, 4])
        for ids, n in (([1, 2, 9, 9], 2), ([1, 2, 9, 9], 3), ([1, 2], 1)):  # changed, identical, shorter
            s.eng.calls.clear()
            text, r = collect(s, ids)
            self.assertEqual((text, r.reused_tokens), ("hi", n))
            self.assertEqual(s.eng.names()[0], "rewind")
            self.assertEqual(s.eng.state[:len(ids)], ids)
            self.assertEqual(s.eng.state, s.fed)
        self.assertEqual(collect(s, [7, 7])[1].reused_tokens, 0)  # nothing in common

    def test_next_turn_keeps_generated_tokens(self):
        s = session()
        h = s.encode([dict(role="user", content="q1")]) + [1, 2, 3]  # tokens no text would encode to
        ids = s.next_turn(h, "q2")
        self.assertEqual(ids, h + [EOS] + s.encode([dict(role="user", content="q2")]))
        self.assertEqual(collect(s, h)[1].ids, list(b"hello"))

    def test_next_turn_unusual_template(self):
        s = session()
        plain = FakeTok.apply_chat_template
        for odd in (lambda t, m, **k: {"input_ids": [len(m)] + plain(t, m)["input_ids"]},       # depends on the history
                    lambda t, m, **k: {"input_ids": [i for i in plain(t, m)["input_ids"] if i != EOS]}):  # no end marker
            s._sep = {}
            with mock.patch.object(FakeTok, "apply_chat_template", odd):
                self.assertIsNone(s.next_turn([1], "q"))

    def test_closing_early_keeps_state_consistent(self):
        s = session("hello")
        gen = s.stream([1, 2, 3, 4, 5, 6])
        next(gen)
        gen.close()
        self.assertEqual(s.fed, s.eng.state)
        self.assertEqual(collect(s, [1, 2, 3, 4, 5, 6])[1].reused_tokens, 4)

    def test_cancel(self):
        polls = iter([False, False, False, True])  # before the chunk, before the first pick (B8), after h, after e
        text, r = collect(session("hello"), [1], cancel=lambda: next(polls))
        self.assertEqual((text, r.finish_reason), ("he", "cancelled"))

    def test_engine_failure_forces_full_reset(self):
        s = session("hello")
        s.eng.fail_at = 1
        with self.assertRaises(OSError):
            collect(s, [1, 2])
        s.eng.calls.clear()
        self.assertEqual(collect(s, [1, 2])[0], "hello")
        self.assertEqual(s.eng.names()[0], "reset_all")

    def test_cache_updated_after_every_chunk_and_token(self):
        s = session("hi")
        s.eng.update_cache = lambda: s.eng.calls.append(("update", []))
        collect(s, [1] * 9)
        self.assertEqual(s.eng.names(), ["reset"] + ["prefill", "update"] * 3 + ["step", "update"] * 2)

    def test_sampling(self):
        import random
        v = np.log(np.array([0.1, 0.5, 0.3, 0.1]))
        rng = random.Random(0)
        got = [g.sample(v, g.Sampling(1.0), rng) for _ in range(4000)]
        np.testing.assert_allclose(np.bincount(got) / 4000, [0.1, 0.5, 0.3, 0.1], atol=0.03)
        self.assertEqual(g.sample(v, g.Sampling(0.0), rng), 1)
        self.assertEqual({g.sample(v, g.Sampling(1.0, top_k=2), rng) for _ in range(200)}, {1, 2})
        self.assertEqual({g.sample(v, g.Sampling(1.0, top_p=0.7), rng) for _ in range(200)}, {1, 2})
        self.assertEqual({g.sample(v, g.Sampling(1.0, top_p=0.0), rng) for _ in range(50)}, {1})
        with self.assertRaises(RuntimeError):
            g.sample(np.array([np.nan, 1.0]), g.Sampling(1.0), rng)

    def test_eos_ids(self):
        self.assertEqual(g.eos_ids({"eos_token_id": [1, 2]}, {"eos_token_id": 3}, types.SimpleNamespace(eos_token_id=4)),
                         {1, 2, 3, 4})


CFG = dict(model_type="qwen3_next", num_hidden_layers=4, num_experts=8, num_experts_per_tok=2, num_attention_heads=4,
           num_key_value_heads=2, head_dim=64, hidden_size=128, moe_intermediate_size=64, rms_norm_eps=1e-6,
           rope_theta=1e4, full_attention_interval=4, quantization=dict(bits=4, group_size=64))


LAY = dict(num_layers=4, num_experts=8, format="pc-blob-v1")


def make_model(d, packed=True, **over):
    d = Path(d)
    cfg = {**CFG, **over}
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "tokenizer.json").write_text("{}")
    (d / "m.safetensors").write_bytes(b"x")
    (d / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"model.layers.0.mlp.switch_mlp.up_proj.weight": "m.safetensors"}}))
    if packed:
        eb = g.blob_bytes(cfg)
        (d / "experts_pc.json").write_text(json.dumps(dict(LAY, blob_bytes=eb)))
        (d / "experts_pc.bin").write_bytes(bytes(4 * 8 * eb))
    return d


def fake_hw(**gpu):
    return dict(ram=dict(total_gb=32, avail_gb=16, source="fake"), mem={},
                gpu=dict(dict(kind="cuda", backend="cuda", name="Fake", free_gb=8, total_gb=8, count=1, source="fake"), **gpu),
                cpu=dict(arch="amd64", logical=8, physical=8, avx2=True, avx512=False, neon=False))


TORCH = dict(version="2.9.1+cu130", cuda="13.0", hip=None)


class Thinking(unittest.TestCase):
    def events(self, s, ids, **k):
        ev = list(s.stream(ids, **k))
        pick = lambda kind: "".join(v for kk, v in ev if kk == kind)  # noqa: E731
        return pick("reasoning"), pick("text"), ev[-1][1]

    def test_split_reasoning_and_answer(self):
        s = think_session(list(b"plan") + [UNTHINK] + list(b"\n\nanswer"))
        ids = s.encode([dict(role="user", content="q")])
        self.assertTrue(s.thinks(ids))
        r, t, res = self.events(s, ids)
        self.assertEqual((r, t.strip()), ("plan", "answer"))
        self.assertEqual(res.reasoning_tokens, 4)
        self.assertEqual(res.completion_tokens, 4 + 1 + 8)
        self.assertIsNotNone(res.reasoning_s)
        self.assertEqual(res.ids, list(b"plan") + [UNTHINK] + list(b"\n\nanswer"))

    def test_model_opens_thinking_itself(self):
        s = think_session([THINK] + list(b"hm") + [UNTHINK] + list(b"ok"))
        r, t, res = self.events(s, [1, 2])
        self.assertEqual((r, t), ("hm", "ok"))

    def test_off_and_plain_models(self):
        s = think_session(list(b"ok"))
        ids = s.encode([dict(role="user", content="q")], "off")
        self.assertFalse(s.thinks(ids))
        self.assertEqual(self.events(s, ids)[:2], ("", "ok"))
        plain = session("ok")  # a tokenizer without think tokens: everything is the answer
        self.assertIsNone(plain.think_ids)
        self.assertEqual(self.events(plain, [1])[:2], ("", "ok"))
        with self.assertRaises(cli.UserError):
            s.encode([dict(role="user", content="q")], "huge")

    def test_unfinished_thinking_stays_reasoning(self):
        s = think_session(list(b"still thinking"))
        r, t, res = self.events(s, s.encode([dict(role="user", content="q")]), max_tokens=5)
        self.assertEqual((r, t, res.finish_reason), ("still", "", "length"))

    def test_budget_wraps_up_and_answers(self):
        eng = FakeEngine(list(b"thinking forever and ever"))
        s = g.Session(eng, ThinkTok(), 4096, {EOS}, chunk=64, model_id="fake")
        real = eng.prefill

        def prefill(ids):
            real(ids)
            if UNTHINK in ids:  # the wrap-up was fed: the model now answers
                eng.reply = list(b"done")

        eng.prefill = prefill
        ids = s.encode([dict(role="user", content="q")])
        r, t, res = self.events(s, ids, think=g.Think(budget=5))
        self.assertEqual(res.think_cut, "tokens")
        self.assertEqual(res.reasoning_tokens, 5)
        self.assertTrue(r.startswith("think") and "long enough" in r and "</think>" not in r)
        self.assertEqual(t, "done")
        self.assertEqual(s.fed, ids + res.ids)  # the engine state is the prompt, the thinking, the wrap-up and the answer
        self.assertIn(UNTHINK, res.ids)

    def test_short_wrap_when_nearly_out_of_tokens(self):
        eng = FakeEngine(list(b"x" * 100))
        s = g.Session(eng, ThinkTok(), 4096, {EOS}, chunk=64, model_id="fake")
        ids = s.encode([dict(role="user", content="q")])
        r, t, res = self.events(s, ids, max_tokens=12, think=g.Think(budget=8))
        self.assertEqual(res.think_cut, "tokens")
        self.assertNotIn("long enough", r)  # only the closing tag fitted
        self.assertIn(UNTHINK, res.ids)
        self.assertLessEqual(res.completion_tokens, 12)

    def test_stray_tags_and_blank_line_not_in_answer(self):
        s = think_session(list(b"hm") + [UNTHINK] + list(b"\n\nok") + [UNTHINK] + list(b"!"))
        r, t, res = self.events(s, s.encode([dict(role="user", content="q")]))
        self.assertEqual((r, t), ("hm", "ok!"))

    def test_no_think_sampling(self):
        s = g.Session(FakeEngine("ok"), ThinkTok(), 4096, {EOS}, defaults=g.Sampling(1.0, 0.95, 20), model_id="fake")
        seen = []
        real = s._pick
        s._pick = lambda h, smp, rng: (seen.append(smp), real(h, smp, rng))[1]
        self.events(s, s.encode([dict(role="user", content="q")], "off"))
        self.assertEqual((seen[0].temperature, seen[0].top_p), (0.7, 0.8))
        seen.clear()
        self.events(s, s.encode([dict(role="user", content="q")]))
        self.assertEqual(seen[0].temperature, 1.0)

    def test_server_follow_up_reuses_tokens(self):
        svc = cli.Service.__new__(cli.Service)
        svc.sess = think_session(list(b"ok"))
        q1 = [dict(role="user", content="q1")]
        ids = svc.sess.encode(q1)
        svc.conv = dict(messages=q1, level="model", text="answer", ids=ids + [7, 8, UNTHINK] + list(b"answer"))
        req = dict(messages=q1 + [dict(role="assistant", content="answer\n"), dict(role="user", content="q2")], think=g.Think())
        got = svc.follow_up(req)
        self.assertEqual(got[:len(svc.conv["ids"])], svc.conv["ids"])  # the thinking the client never saw is kept
        for bad in (dict(req, think=g.Think("off")),
                    dict(req, messages=q1 + [dict(role="assistant", content="other"), dict(role="user", content="q2")]),
                    dict(req, messages=q1 + [dict(role="user", content="q2")])):
            self.assertIsNone(svc.follow_up(bad))

    def test_answer_room(self):
        s = think_session(list(b"x" * 3000))
        r, t, res = self.events(s, s.encode([dict(role="user", content="q")]), max_tokens=1200)
        self.assertEqual(res.think_cut, "room")
        self.assertEqual(res.reasoning_tokens, 1200 - 512)
        self.assertLessEqual(res.completion_tokens, 1200)
        self.assertEqual(len(res.ids), res.completion_tokens)  # the wrap-up counts: usage matches the context used

    def test_time_budget(self):
        s = think_session(list(b"x" * 50))
        with mock.patch.object(g.time, "perf_counter", side_effect=itertools.count(0, 1.0)):
            r, t, res = self.events(s, s.encode([dict(role="user", content="q")]), think=g.Think(seconds=6))
        self.assertEqual(res.think_cut, "time")
        self.assertLess(res.reasoning_tokens, 10)

    def test_next_turn_per_level(self):
        s = think_session(list(b"ok"))
        h = s.encode([dict(role="user", content="q1")]) + [1, 2]
        on, off = s.next_turn(h, "q2"), s.next_turn(h, "q2", "off")
        self.assertEqual(on[-1], THINK)
        self.assertEqual(off[-2:], [THINK, UNTHINK])

    def test_parse_think(self):
        P = cli.parse_think
        self.assertEqual(P({}), g.Think())
        self.assertEqual(P({"reasoning_effort": "xhigh"}).level, "max")
        self.assertEqual(P({"reasoning_effort": "medium"}).level, "high")
        self.assertEqual(P({"reasoning": {"effort": "none"}}).level, "off")
        self.assertEqual(P({"chat_template_kwargs": {"enable_thinking": False}}).level, "off")
        self.assertEqual(P({"think": False}).level, "off")
        self.assertEqual(P({"thinking_budget": 300}).budget, 300)
        self.assertEqual(P({"reasoning_budget_tokens": 0}, g.Think(budget=9)).budget, None)
        self.assertEqual(P({"reasoning_time_s": 30}).seconds, 30)
        self.assertEqual(P({"thinking_budget": -1}, g.Think(budget=9)).budget, None)  # llama.cpp: unlimited
        self.assertEqual(P({"thinking_budget": 2048.0}).budget, 2048)
        self.assertEqual(P({"reasoning": {"max_tokens": 64}}).budget, 64)
        self.assertEqual(P({"think": "medium"}).level, "high")  # Ollama
        self.assertEqual(P({"chat_template_kwargs": {"reasoning_effort": "low"}}).level, "low")
        self.assertEqual(P({}, g.Think("low", 50)).level, "low")
        for bad in ({"reasoning_effort": "lots"}, {"chat_template_kwargs": 1}, {"think": "yes"}, {"thinking_budget": -2},
                    {"thinking_budget": 2.5}, {"chat_template_kwargs": {"reasoning_effort": "lots"}}):
            with self.assertRaises(cli.HTTPError):
                P(bad)
        req = cli.parse_chat({"messages": [{"role": "assistant", "content": "a", "reasoning_content": "r"},
                                           {"role": "user", "content": "q"}], "reasoning_effort": "low"}, "m", g.Sampling())
        self.assertEqual(req["messages"][0]["reasoning_content"], "r")
        self.assertEqual(req["think"].level, "low")

    def test_cli_options(self):
        a = args("--thinking", "off", "--thinking-budget", "100", "--thinking-time", "20", "--hide-thinking")
        self.assertEqual(cli.think_of(a), g.Think("off", 100, 20.0))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            args("run", "--thinking", "lots")


class DeviceSampling(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch sampling backend")
    def test_same_draws_as_host(self):
        import random
        import torch
        from pockettitan import generate as g
        x = torch.randn(5000, generator=torch.Generator().manual_seed(1)) * 3
        for s in (g.Sampling(0.7, 0.8, 20), g.Sampling(0.6, 0.95, 0), g.Sampling(1.0, 1.0, 0), g.Sampling(0.7, 0.999999, 0)):
            for i in range(30):
                self.assertEqual(g.sample(x, s, random.Random(i)), g.sample(x.numpy(), s, random.Random(i)), (s, i))


class Telemetry(unittest.TestCase):
    def test_publish_and_follow(self):
        from pockettitan import telemetry as tm
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tm, "LIVE_DIR", Path(d)):
            eng = types.SimpleNamespace(stats={"tokens": 5}, L=2, E=4, k=2, EB=1000, nA=1, nB=1, loc={(0, 1): ("A", 0)},
                                        uses={(0, 1): 3}, phase="decode")
            pub = tm.attach(eng, "Fake-80B")
            pub.tick()
            svc = tm.LiveService()
            st = svc.stats(with_map=True)
            self.assertEqual(st["model"], "Fake-80B")
            self.assertEqual(st["watching"]["pid"], os.getpid())
            self.assertEqual(st["engine"]["counters"]["tokens"], 5)
            self.assertEqual(st["map"]["layers"], 2)
            pub.extra = dict(live=dict(phase="thinking", written=1), history=[dict(tokens=3)])
            pub.tick(force=True)
            st = svc.stats()
            self.assertEqual((st["live"]["phase"], st["history"][0]["tokens"]), ("thinking", 3))
            pub.close()
            self.assertEqual(svc.stats()["model"], "no model running")
            (Path(d) / "999999.json").write_text("{}")  # a dead process: its file is removed
            tm.current()
            self.assertFalse((Path(d) / "999999.json").exists())

    def test_map_file(self):
        """The map (big) is written to its own file only when recomputed; the live file (read every second) stays small."""
        from pockettitan import telemetry as tm
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tm, "LIVE_DIR", Path(d)):
            eng = types.SimpleNamespace(stats={"tokens": 1}, L=2, E=4, k=2, EB=1000, nA=1, nB=1, loc={(0, 1): ("A", 0)},
                                        uses={(0, 1): 3, (1, 2): 1})
            pub = tm.attach(eng, "Fake-80B")
            pub.tick()
            live, mp = Path(d) / f"{os.getpid()}.json", Path(d) / f"{os.getpid()}.map.json"
            main = json.loads(live.read_text())
            self.assertNotIn("map", main)
            self.assertIsNotNone(main["map_at"])
            self.assertEqual(json.loads(mp.read_text())["layers"], 2)
            svc = tm.LiveService()
            self.assertIsNone(svc.stats()["map"])  # only on request
            st = svc.stats(with_map=True)
            self.assertEqual((st["map"]["experts"], st["map_at"]), (4, main["map_at"]))
            mp.write_text("{}")  # not rewritten by a tick that does not recompute the map
            pub.tick(force=True)
            self.assertEqual(mp.read_text(), "{}")
            pub.last_map -= tm.MAP_EVERY_S  # time for a new map
            pub.tick(force=True)
            self.assertEqual(json.loads(mp.read_text())["layers"], 2)
            pub.close()
            self.assertFalse(live.exists() or mp.exists())
            for n in ("999999.map.json", "999999.json.tmp"):  # leftovers of a dead process
                (Path(d) / n).write_text("{}")
            tm.current()
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_off(self):
        from pockettitan import telemetry as tm
        with mock.patch.dict(os.environ, {"POCKETTITAN_LIVE": "0"}):
            self.assertIsNone(tm.attach(object(), "m"))

    def test_ensure_monitor_skips_busy_port_and_switch(self):
        from pockettitan import telemetry as tm
        with socket.socket() as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            with mock.patch.dict(os.environ, {"POCKETTITAN_MONITOR": "1"}), mock.patch("subprocess.Popen") as po:
                self.assertFalse(tm.ensure_monitor(port))  # something listens: nothing started
                po.assert_not_called()
        self.assertFalse(tm.ensure_monitor(port))  # POCKETTITAN_MONITOR=0 (set for all tests)

    def test_live_stats_serves_last_good_on_error(self):
        from pockettitan import telemetry as tm
        svc = tm.LiveService()
        with mock.patch.object(svc, "_stats", return_value={"model": "m"}):
            self.assertEqual(svc.stats(), {"model": "m"})
        with mock.patch.object(svc, "_stats", side_effect=ValueError("bad file")):
            r = svc.stats()
        self.assertEqual(r["model"], "m")
        self.assertIn("bad file", r["stale"])


class Temp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        p = mock.patch.object(ac, "CACHE", self.d / "hw.json")  # never touch the user's cache
        p.start()
        self.addCleanup(p.stop)


class Checks(Temp):
    def platform(self, system, machine="x86_64", torch=TORCH, missing=(), **gpu):
        return g.check_platform(fake_hw(**gpu), system, machine, torch, lambda n: n not in missing, lambda s: None)

    def test_platforms(self):
        w = self.platform("Windows", "AMD64")
        self.assertEqual((w["engine"], w["status"], w["problems"]), ("fast", "tested", []))
        self.assertEqual(self.platform("Linux")["status"], "untested")
        m = self.platform("Darwin", "arm64")
        self.assertEqual((m["engine"], m["status"]), ("mlx", "tested"))
        for kw in (dict(system="Darwin"), dict(system="FreeBSD"), dict(system="Linux", machine="aarch64"),
                   dict(system="Linux", kind="none"), dict(system="Linux", backend="rocm")):
            p = self.platform(**kw)
            self.assertEqual((p["engine"], p["status"]), (None, "unsupported"), kw)
            self.assertTrue(p["problems"], kw)

    def test_packages(self):
        self.assertIn("not a CUDA build", self.platform("Windows", torch=dict(version="2.9+cpu", cuda=None, hip=None))
                      ["problems"][0])
        p = self.platform("Linux", torch=None, missing=("triton",))
        self.assertEqual(p["engine"], "fast")
        self.assertIn("torch, triton", p["problems"][0])

    def test_gpu_probe_failure_is_reported(self):
        with mock.patch.object(ac, "probe_gpu", side_effect=ValueError("[N/A]")):
            hw = g.probe_hw()
        self.assertEqual(hw["gpu"]["kind"], "none")
        self.assertIn("[N/A]", hw["gpu"]["note"])

    def test_model_ok(self):
        m = g.check_model(make_model(self.d))
        self.assertEqual((m["problems"], m["unpacked"]), ([], None))

    def test_model_problems(self):
        for over, word in ((dict(model_type="llama"), "model_type"), (dict(quantization=None), "not quantized"),
                           (dict(quantization=dict(bits=8, group_size=64)), "4-bit"),
                           (dict(quantization={**CFG["quantization"], "a.switch_mlp.b": dict(bits=8)}), "per-layer"),
                           (dict(mlp_only_layers=[0]), "dense"), (dict(num_experts=None), "num_experts"),
                           (dict(rope_scaling={"type": "x"}), "rope_scaling")):
            m = g.check_model(make_model(self.d, **over)) if over.get("num_experts", 1) else \
                g.check_model(make_model(self.d, packed=False, **over))
            self.assertTrue(any(word in p for p in m["problems"]), (over, m["problems"]))
        self.assertFalse(g.check_model(make_model(self.d), "mlx")["problems"])  # Qwen3-Next runs on the Mac too (shared core)

    def test_not_a_model(self):
        for p in (self.d, self.d / "nope"):
            with self.assertRaises(g.UserError):
                g.check_model(p)
        f = self.d / "m.gguf"
        f.write_bytes(b"")
        with self.assertRaisesRegex(g.UserError, "GGUF"):
            g.check_model(f)

    def test_incomplete(self):
        make_model(self.d)
        (self.d / "m.safetensors").unlink()
        self.assertIn("missing", g.check_model(self.d)["problems"][0])
        make_model(self.d)
        with open(self.d / "experts_pc.bin", "r+b") as f:
            f.truncate(100)
        self.assertIn("wrong size", g.check_model(self.d)["unpacked"])
        (self.d / "experts_pc.json").unlink()
        self.assertIn("not packed", g.check_model(self.d)["unpacked"])

    def test_layout_format(self):
        make_model(self.d)
        lay = json.loads((self.d / "experts_pc.json").read_text())
        for fmt, to, word in (("pc-blob-v1", None, None), ("pc-blob-v2", None, None), ("pc-blob-v9", None, "unknown format"),
                              ("converting", "pc-blob-v2", "python -m pockettitan.planes"),
                              ("converting", "pc-blob-v1", "--back")):
            (self.d / "experts_pc.json").write_text(json.dumps(dict(lay, format=fmt, to=to)))
            u = g.check_model(self.d)["unpacked"]
            self.assertIsNone(u) if word is None else self.assertIn(word, u)
            if fmt == "converting":
                self.assertNotIn("pockettitan pack", u)

    def test_own_sizes_must_respect_own_budget(self):
        for o in (dict(budget_gb=8, vram_gb=5.0), dict(budget_gb=8, vram_gb=5.0, ram_gb=5.0),
                  dict(budget_gb=8, ram_gb=6.0), dict(ram_budget_gb=4, ram_gb=4.0), dict(vram_budget_gb=4, vram_gb=4.0)):
            with self.assertRaisesRegex(g.UserError, "budget-gb", msg=o):
                self.configure(**o)
        for o in (dict(budget_gb=8, vram_gb=1.0, ram_gb=1.0), dict(ram_budget_gb=6, ram_gb=4.0), dict(budget_gb=8)):
            self.assertIsNotNone(self.configure(**o)[0], o)

    BIG = dict(num_hidden_layers=48, num_experts=512, num_experts_per_tok=10, hidden_size=2048, moe_intermediate_size=512,
               head_dim=256)

    def configure(self, hw=None, engine="fast", **o):
        m = g.check_model(make_model(self.d, packed=False, **self.BIG))
        return g.configure(hw or fake_hw(), m, engine, g.Options(**o))

    def test_configure_auto_and_overrides(self):
        st, pl, _, why = self.configure()
        self.assertIsNone(why)
        for k in ("vram_gb", "ram_gb", "skip_tau", "runahead"):
            self.assertEqual(st[k], pl[k])
        st = self.configure(vram_gb=1.0, ram_gb=2.0, skip_tau=0.0, runahead=0, max_ctx=1024)[0]
        self.assertEqual((st["vram_gb"], st["ram_gb"], st["skip_tau"], st["runahead"], st["max_ctx"]), (1, 2, None, 0, 1024))
        small = self.configure(vram_gb=0.5, ram_gb=0.5)[0]  # quality rule follows the user's smaller cache
        self.assertLess(small["skip_tau"] or 0, 0.07)
        self.assertIsNone(self.configure(quality="exact")[0]["skip_tau"])
        st = self.configure(cpu_experts=False)[0]
        self.assertEqual((st["skip_tau"], st["runahead"]), (None, 0))

    def test_configure_larger_context_costs_vram(self):
        self.assertLess(self.configure(max_ctx=32768)[0]["vram_gb"], self.configure(max_ctx=1024)[0]["vram_gb"])

    def test_monitor_platforms(self):
        """Mac (MLX, unified memory) and machines without psutil still give memory numbers."""
        import types
        from pockettitan import monitor as mo
        fake = types.ModuleType("mlx"); fake.core = types.SimpleNamespace(get_active_memory=lambda: 2 * 2**30)
        with mock.patch.dict(sys.modules, {"mlx": fake, "mlx.core": fake.core}):
            self.assertEqual(mo.gpu_memory(), dict(ours_gb=2.0, unified=True))
        with mock.patch.object(mo, "_psutil", lambda: None):
            self.assertGreater(mo.process_memory()["rss_gb"], 0)
            self.assertGreater(mo.system_memory()["total_gb"], 0)

    def test_configure_errors(self):
        st, _, _, why = self.configure(fake_hw(free_gb=0.1))
        self.assertIsNone(st)
        self.assertIn("VRAM", why)
        self.assertIsNotNone(self.configure(fake_hw(free_gb=0.1), vram_gb=1, ram_gb=1)[0])
        for o in (dict(max_ctx=10), dict(max_ctx=10 ** 7), dict(ram_gb=0.0), dict(cpu_experts=False, skip_tau=0.1),
                  dict(skip_tau=0, sub_ranks=32), dict(cpu_experts=False, prefill_tau=0.15)):
            with self.assertRaises(g.UserError):
                self.configure(**o)
        st = self.configure(skip_tau=0.1, sub_ranks=32, prefill_tau=0.15)[0]
        self.assertEqual((st["skip_tau"], st["sub_ranks"], st["prefill_tau"]), (0.1, 32, 0.15))

    def test_never_benchmarks_the_disk_implicitly(self):
        with mock.patch.object(ac, "probe_disk", side_effect=AssertionError):
            g.configure(fake_hw(), g.check_model(make_model(self.d)), "fast", g.Options())
        self.assertFalse((self.d / "hw.json").exists())


class Commands(Temp):
    def main(self, *argv, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(stdin)), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def test_help_and_doctor_import_nothing_heavy(self):
        code = ("import sys, pockettitan.cli as c\nfrom pockettitan import generate as g\n"
                "for m in ('torch','triton','transformers','numpy','psutil','mlx'): sys.modules[m] = None\n"
                "g.find_spec = lambda n: None\n"
                "g.ac.probe_gpu = lambda: dict(kind='none', name='', free_gb=0, total_gb=0, count=0, source='none')\n"
                "try: c.main(['serve', '--help'])\nexcept SystemExit as e: assert e.code == 0\n"
                "sys.exit(10 + c.main(['doctor']))")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                           env={**__import__("os").environ, "POCKETTITAN_MODEL": ""})
        self.assertEqual(r.returncode, 11, r.stderr)
        self.assertIn("NOT ready", r.stdout)

    def test_every_help(self):
        for c in ([], ["doctor"], ["pack"], ["run"], ["serve"]):
            rc, out, _ = self.main(*c, "--help")
            self.assertEqual(rc, 0)
            self.assertIn("usage: pockettitan", out)
        self.assertEqual(self.main()[0], 2)

    def test_bad_flags(self):
        for f in (["--temperature", "nan"], ["--top-p", "2"], ["--max-ctx", "x"], ["--vram-gb", "-1"], ["-n", "0"],
                  ["--budget-gb", "8", "--ram-budget-gb", "4"]):
            self.assertEqual(self.main("run", "-m", "x", *f, "hi")[0], 2, f)

    def test_missing_model(self):
        with mock.patch.dict("os.environ", {"POCKETTITAN_MODEL": ""}):
            for c in (["run", "hi"], ["pack"], ["serve"], []):
                rc, _, err = self.main(*c)
                self.assertEqual(rc, 2)
                self.assertIn("--model", err)

    def doctor(self, *argv, pf=None):
        pf = pf or dict(engine="fast", status="tested", problems=[], notes=[])
        with mock.patch.object(g, "probe_hw", fake_hw), mock.patch.object(g, "check_platform", lambda hw: pf):
            return self.main("doctor", *argv)

    def test_doctor(self):
        make_model(self.d)
        rc, out, _ = self.doctor("-m", str(self.d))
        self.assertEqual(rc, 0, out)
        self.assertIn("result    ready", out)
        rc, out, _ = self.doctor("-m", str(self.d), "--json")
        self.assertTrue(json.loads(out)["ok"])
        (self.d / "experts_pc.bin").unlink()
        rc, out, _ = self.doctor("-m", str(self.d))
        self.assertEqual(rc, 1)
        self.assertIn("pockettitan pack", out)

    def test_gsq_doctor_text_json_and_disk(self):
        gsq = {"gguf": "example.gguf"}
        model = dict(id="test", gsq=gsq, problems=[], unpacked=None)
        plan = (dict(engine="mlx", gsq=gsq), dict(ram_gb=1.5), dict(resident_gb=1.9, kv_gb=0.26), None)
        with (mock.patch.object(g, "check_model", return_value=model),
              mock.patch.object(g, "configure", return_value=plan),
              mock.patch.object(cli.ac, "probe_disk", return_value={"gbps": 1.25}) as probe):
            rc, out, _ = self.doctor("-m", "test")
            self.assertEqual(rc, 0)
            self.assertIn("GSQ skeleton", out)
            probe.assert_not_called()
            rc, out, _ = self.doctor("-m", "test", "--disk-test", "--json")
            self.assertEqual(json.loads(out)["disk"]["gbps"], 1.25)
            probe.assert_called_once_with("example.gguf", 1 << 20, sample_mb=64)
            probe.side_effect = OSError("read failed")
            rc, out, _ = self.doctor("-m", "test", "--disk-test", "--json")
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(out)["ok"])

    def test_verbose_commands(self):
        rc, out, err = self.chat(session("hello"), "/thinking off", "/thinking show", "/stats", "/help", "hi")
        self.assertEqual(rc, 0)
        self.assertIn("low · shown", err)
        self.assertIn("status", err)
        self.assertIn("/thinking show|hide", err)
        self.assertIn("prompt tokens", err)

    def test_doctor_unsupported(self):
        make_model(self.d)
        rc, out, _ = self.doctor("-m", str(self.d), pf=dict(engine=None, status="unsupported", problems=["no GPU"], notes=[]))
        self.assertEqual(rc, 1)
        self.assertIn("PROBLEM: no GPU", out)
        rc, out, _ = self.doctor("-m", str(self.d / "nope"))
        self.assertEqual(rc, 1)
        self.assertIn("no config.json", out)

    def pack(self, fn, *argv):
        mod = types.ModuleType("pockettitan.pack_pc")
        mod.main = fn
        with mock.patch.dict(sys.modules, {"pockettitan.pack_pc": mod}), \
                mock.patch.object(cli.platform, "system", lambda: "Windows"):
            return self.main("pack", "-m", str(self.d), *argv)

    def test_pack(self):
        make_model(self.d, packed=False)

        def good(src, dst):
            eb = g.blob_bytes(CFG)
            Path(dst).write_bytes(bytes(32 * eb))
            Path(dst).with_suffix(".json").write_text(json.dumps(dict(LAY, blob_bytes=eb)))

        def interrupted(src, dst):
            Path(dst).write_bytes(b"half")
            raise KeyboardInterrupt
        with mock.patch.object(cli.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=1e6)):
            rc, _, err = self.pack(good)
            self.assertEqual(rc, 2)
            self.assertIn("disk space", err)
        with mock.patch.object(cli.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=1e12)):
            self.assertEqual(self.pack(interrupted)[0], 130)
            self.assertFalse((self.d / "experts_pc.bin").exists() or (self.d / "experts_pc.partial").exists())
            self.assertEqual(self.pack(good)[0], 0)
            self.assertIsNone(g.check_model(self.d)["unpacked"])
            self.assertIn("already packed", self.pack(interrupted)[1])
            self.assertEqual(self.pack(interrupted, "--force")[0], 130)
            self.assertIsNone(g.check_model(self.d)["unpacked"])  # the old file survives

    def test_pack_replaces_safely(self):
        make_model(self.d)
        js, bn = self.d / "experts_pc.json", self.d / "experts_pc.bin"
        old_js = json.dumps(dict(json.loads(js.read_text()), format="pc-blob-v2"))
        js.write_text(old_js)
        old_bn = bn.read_bytes()
        stale = [self.d / n for n in ("experts_pc.partial", "experts_pc_new.partial", "experts_pc_new.json")]
        for f in stale:
            f.write_bytes(b"old")
        (self.d / "experts_pc.journal").write_bytes(b"x")
        log, real = [], cli.os.replace

        def good(src, dst):
            log.append("pack")
            self.assertEqual(js.read_text(), old_js)  # the old pair is still whole
            self.assertFalse(any(f.exists() for f in stale))
            Path(dst).write_bytes(b"\1" * len(old_bn))
            Path(dst).with_suffix(".json").write_text(json.dumps(dict(json.loads(old_js), format="pc-blob-v1")))

        def replace(a, b):
            log.append(Path(b).name)
            if Path(b) == bn:
                self.assertFalse(js.exists())  # no .json while the .bin changes
            real(a, b)

        def space(p):
            self.assertFalse(any(f.exists() for f in stale))
            return types.SimpleNamespace(free=1e12)

        def refuse(a, b):
            raise PermissionError("in use")
        with mock.patch.object(cli.shutil, "disk_usage", space):
            with mock.patch.object(cli, "in_use", lambda p: True):
                rc, _, err = self.pack(good, "--force")
                self.assertEqual((rc, log), (2, []))  # noticed before packing
                self.assertIn("in use", err)
            with mock.patch.object(cli.os, "replace", refuse):
                self.assertEqual(self.pack(good, "--force")[0], 2)
            self.assertEqual((js.read_text(), bn.read_bytes()), (old_js, old_bn))
            log.clear()
            with mock.patch.object(cli.os, "replace", replace), \
                    mock.patch.object(cli, "fsync", lambda p: log.append("fsync " + p.name)):
                self.assertEqual(self.pack(good, "--force")[0], 0)
        self.assertEqual(log, ["pack", "fsync experts_pc_new.partial", "fsync experts_pc_new.json", bn.name, js.name])
        self.assertEqual((json.loads(js.read_text())["format"], bn.read_bytes()[:1]), ("pc-blob-v1", b"\1"))
        self.assertFalse((self.d / "experts_pc.journal").exists())

    def test_pack_leaves_a_conversion_alone(self):
        make_model(self.d)
        js = self.d / "experts_pc.json"
        js.write_text(json.dumps(dict(json.loads(js.read_text()), format="converting", to="pc-blob-v2", done=3)))
        never = mock.Mock(side_effect=AssertionError)
        rc, _, err = self.pack(never)
        self.assertEqual(rc, 2)
        self.assertIn("pockettitan.planes", err)
        from pockettitan.planes import _lock
        with _lock(self.d / "experts_pc.lock"):
            rc, _, err = self.pack(never, "--force")
        self.assertEqual(rc, 2)
        self.assertIn("running", err)
        never.assert_not_called()

    @unittest.skipUnless(sys.platform == "win32", "Windows file sharing")
    def test_in_use(self):
        f = self.d / "f"
        self.assertFalse(cli.in_use(f))
        f.write_bytes(b"x")
        self.assertFalse(cli.in_use(f))
        with open(f, "rb"):
            self.assertTrue(cli.in_use(f))
        self.assertFalse(cli.in_use(f))

    def test_mac_pack_same_file(self):
        """macOS packs the same experts_pc.bin as the PC, in the model directory (one file for every system)."""
        make_model(self.d, packed=False, model_type="qwen3_moe")
        done = []

        def good(src, dst):
            done.append(Path(dst).parent)
            eb = g.blob_bytes(dict(CFG, model_type="qwen3_moe"))
            Path(dst).write_bytes(bytes(32 * eb))
            Path(dst).with_suffix(".json").write_text(json.dumps(dict(LAY, blob_bytes=eb)))
        mod = types.ModuleType("pockettitan.pack_pc")
        mod.main = good
        with mock.patch.dict(sys.modules, {"pockettitan.pack_pc": mod}),                 mock.patch.object(cli.platform, "system", lambda: "Darwin"),                 mock.patch.object(cli.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=1e12)):
            rc, out, err = self.main("pack", "-m", str(self.d))
            self.assertEqual(rc, 0, err)
            self.assertEqual(done, [self.d])
            self.assertTrue((self.d / "experts_pc.bin").exists())
            self.assertIn("already packed", self.main("pack", "-m", str(self.d))[1])
            self.assertEqual(self.main("pack", "-m", str(self.d), "--out", str(self.d / "x"))[0], 2)

    def test_run(self):
        s = session("hello")
        with mock.patch.object(cli, "prepare", lambda a: s):
            rc, out, err = self.main("run", "-m", "x", "say", "hi")
        self.assertEqual((rc, out), (0, "hello\n"))
        self.assertIn("tok/s", err)
        self.assertTrue(s.eng.closed)
        self.assertIn(bytes(s.eng.calls[1][1]), b"user:say hi")

    def test_job_queue(self):
        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)
        src = home / "code.py"
        src.write_text("def f(): return 1" + chr(10), encoding="utf-8")
        with mock.patch.dict(os.environ, {"POCKETTITAN_HOME": str(home)}):
            rc, out, _ = self.main("job", "add", "review", "this", "-f", str(src))
            self.assertEqual(rc, 0)
            self.assertIn("queued", out)
            self.assertIn("queued", self.main("job", "list")[1])
            s = session("looks fine")
            with mock.patch.object(cli, "prepare", lambda a: s):
                self.assertEqual(self.main("job", "run", "-m", "x", "-q")[0], 0)
            self.assertIn(b"def f(): return 1", bytes(i for c in s.eng.calls if c[0] == "prefill" for i in c[1] if i < 256))  # the file went into the prompt
            j = json.loads(next((home / "jobs").glob("*.json")).read_text(encoding="utf-8"))
            self.assertEqual(j["status"], "done")
            self.assertEqual(Path(j["out"]).read_text(encoding="utf-8"), "looks fine" + chr(10))
            self.assertIn("no queued jobs", self.main("job", "run", "-m", "x")[1])
            self.assertEqual(self.main("job", "add", stdin="  ")[0], 2)
            (home / "jobs" / "bad.json").write_text("{", encoding="utf-8")
            self.main("job", "add", "too", "long", "-f", str(src))
            s2 = session("x", max_ctx=8)
            with mock.patch.object(cli, "prepare", lambda a: s2):
                self.assertEqual(self.main("job", "run", "-m", "x", "-q")[0], 1)  # report failure without blocking subsequent jobs
            self.assertIn("failed", self.main("job", "list")[1])
            self.assertFalse((home / "jobs" / "run.lock").exists())
            self.assertEqual(self.main("job", "add", "t", "-o", str(home / "nope" / "a.md"))[0], 2)
            from pockettitan import jobs as J
            d = J.jobs_dir()
            j = J.new(d, "cut off", [])
            j["status"] = "running"  # a crash left it running, and an empty lock file behind
            J.save(d, j)
            (d / "run.lock").write_text("", encoding="utf-8")
            os.utime(d / "run.lock", (time.time() - 60, time.time() - 60))
            with mock.patch.object(cli, "prepare", lambda a: session("again")):
                self.assertEqual(self.main("job", "run", "-m", "x", "-q")[0], 0)
            self.assertEqual(J.load(d, j["id"])["status"], "done")
            self.assertIsNone(J.answer_of(dict(out=str(src)), inside=d))  # the API reads answers only in the jobs folder

    def test_run_stdin_and_overflow(self):
        s = session("hello", max_ctx=64)
        with mock.patch.object(cli, "prepare", lambda a: s):
            self.assertEqual(self.main("run", "-m", "x", "-q", stdin="prompt")[:2], (0, "hello\n"))
            rc, _, err = self.main("run", "-m", "x", "y" * 100)
        self.assertEqual(rc, 2)
        self.assertIn("does not fit", err)
        self.assertEqual(self.main("run", "-m", "x", stdin="  ")[0], 2)

    def test_prepare_reports_platform_problem(self):
        pf = dict(engine=None, status="unsupported", problems=["no NVIDIA GPU"], notes=[])
        with mock.patch.object(g, "probe_hw", fake_hw), mock.patch.object(g, "check_platform", lambda hw: pf):
            rc, _, err = self.main("run", "-m", "x", "hi")
        self.assertEqual(rc, 2)
        self.assertIn("no NVIDIA GPU", err)

    def chat(self, sess, *lines, verbose=True):  # verbose: the full statistics line (reused tokens...)
        out, err, it = io.StringIO(), io.StringIO(), iter(lines)

        def ask(prompt=""):
            try:
                return next(it)
            except StopIteration:
                raise EOFError from None
        with mock.patch("builtins.input", ask), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.chat_loop(sess, args("-m", "x", *(["-v"] if verbose else [])))
        return rc, out.getvalue(), err.getvalue()

    def test_chat_turns(self):
        s = session("hi")
        rc, out, err = self.chat(s, "q1", "", "/what", "q2", "/reset", "q3", "/exit", "never")
        self.assertEqual((rc, out), (0, "hi\nhi\nhi\n"))
        self.assertEqual(err.count("reused"), 1)  # q2 continues q1; q3 follows /reset
        self.assertEqual(s.eng.state[:13], list(b"user:q3") + [EOS] + list(b"assis"))

    def test_chat_overflow_recovers(self):
        rc, out, err = self.chat(session("hi", max_ctx=64), "x" * 100, "ok")
        self.assertEqual((rc, out), (0, "hi\n"))
        self.assertIn("/reset", err)

    def test_chat_keeps_tokens_the_text_cannot_reproduce(self):
        s = session("a\N{EURO SIGN}")  # cut in the middle of a character: the text ends in U+FFFD
        with mock.patch.object(s.eng, "update_cache", lambda: None), contextlib.redirect_stderr(io.StringIO()):
            a = args("-m", "x", "-n", "2")
            it = iter(["q1", "q2", "/exit"])
            with mock.patch("builtins.input", lambda p: next(it)), contextlib.redirect_stdout(io.StringIO()):
                cli.chat_loop(s, a)
        self.assertEqual(s.eng.names().count("reset"), 1)  # the second turn continued the first
        self.assertIn(b"assistant:a\xe2", bytes(t for t in s.eng.state if t < 256))

    def test_chat_brief_screen(self):  # the default chat: ready + commands, one line under each answer, /stats, /new
        s = session("hi")
        rc, out, err = self.chat(s, "q1", "/stats", "/new", "/help", "/thinking show", "/thinking off", "/nope", "q2", verbose=False)
        self.assertEqual((rc, out), (0, "hi\nhi\n"))
        self.assertTrue(err.lstrip().startswith("ready"), err)
        self.assertEqual(sum(ln.startswith("[Stats]") for ln in err.splitlines()), 2, err)  # one footer per answer
        for w in ("% full", "status", "new chat", "/thinking show|hide", "shown", "thinking off", "/help lists"):
            self.assertIn(w, err)
        self.assertNotIn("settings:", err)
        self.assertNotIn("\x1b[", err)  # no colour codes off a terminal
        self.assertEqual(err.count("[Answer]"), 2)
        self.assertIn("[You]", err)

    def test_chat_brief_errors_and_ctrl_c(self):
        s = session("hello")
        s.eng.fail_at = 1
        rc, out, err = self.chat(s, "q1", "q2", verbose=False)
        self.assertEqual(rc, 0)
        self.assertIn("error", err)
        self.assertIn("ask again or /new", err)
        self.assertNotIn("Traceback", err)

        def ask(prompt=""):  # Ctrl+C twice at the prompt quits; once only warns
            raise KeyboardInterrupt
        e2 = io.StringIO()
        with mock.patch("builtins.input", ask), contextlib.redirect_stderr(e2), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.chat_loop(session("x"), args("-m", "x")), 0)
        self.assertEqual(e2.getvalue().count("Ctrl+C again to quit"), 1)

    def test_chat_survives_engine_errors(self):
        s = session("hello")
        s.eng.fail_at = 1
        rc, out, err = self.chat(s, "q1", "q2")
        self.assertEqual(rc, 0)
        self.assertTrue(out.endswith("hello\n"), out)
        self.assertEqual(err.count("error:"), 1)
        self.assertIn("OSError: disk read failed", err)
        self.assertNotIn("Traceback", err)
        self.assertIn("reset_all", s.eng.names())

    def test_run_engine_error_is_one_line(self):
        s = session("hello")
        s.eng.fail_at = 0
        with mock.patch.object(cli, "prepare", lambda a: s):
            rc, _, err = self.main("run", "-m", "x", "-q", "hi")
        self.assertEqual((rc, err.count("\n")), (1, 1), err)
        self.assertTrue(s.eng.closed)

    def test_load_errors_are_one_line(self):
        class OutOfMemoryError(RuntimeError):
            pass
        tf, torch, fn = (types.ModuleType(n) for n in ("transformers", "torch", "pockettitan.fast_next"))
        tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda p: types.SimpleNamespace(chat_template="x"))
        torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        m = g.check_model(make_model(self.d))
        for e, word in ((OutOfMemoryError("CUDA out of memory"), "--vram-gb"), (OSError("disk"), "disk"),
                        (RuntimeError("build failed:\nx\ny"), "build failed: x y"), (AssertionError(), "AssertionError")):
            fn.make_engine = mock.Mock(side_effect=e)
            with mock.patch.dict(sys.modules, {"transformers": tf, "torch": torch, "pockettitan.fast_next": fn}), \
                    self.assertRaises(g.UserError) as c:
                g.load(m, dict(engine="fast", max_ctx=512))
            self.assertIn(word, str(c.exception))
            self.assertNotIn("\n", str(c.exception))

    def test_load_sets_rewind_only_for_qwen3_moe(self):
        tf, torch, fn = (types.ModuleType(n) for n in ("transformers", "torch", "pockettitan.fast_next"))
        tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda p: types.SimpleNamespace(chat_template="x"))
        torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        eng = types.SimpleNamespace(pos=9, route_log=[1])
        fn.make_engine = lambda p, **k: eng
        with mock.patch.dict(sys.modules, {"transformers": tf, "torch": torch, "pockettitan.fast_next": fn}):
            for mt in ("qwen3_next", "qwen3_moe"):
                s = g.load(g.check_model(make_model(self.d, model_type=mt)), dict(engine="fast", max_ctx=512))
                self.assertEqual(s.rewind is not None, mt == "qwen3_moe")
        s.rewind(4)
        self.assertEqual((eng.pos, eng.route_log), (4, []))

    def test_planner_warnings_are_shown(self):
        make_model(self.d, model_type="qwen3_moe")
        pf = dict(engine="fast", status="tested", problems=[], notes=[])
        for q in ([], ["-q"]):
            with mock.patch.object(g, "probe_hw", fake_hw), mock.patch.object(g, "check_platform", lambda hw: pf), \
                    mock.patch.object(g, "load", lambda m, st: session()):
                rc, _, err = self.main("run", "-m", str(self.d), *q, "hi")
            self.assertEqual(rc, 0, err)
            self.assertEqual("warning: qwen3_moe" in err, not q, err)

    def test_ctrl_c_stops_between_tokens(self):
        s = session("hello")
        real = s.eng.step

        def step(t):
            if s.eng.n == 1:
                signal.raise_signal(signal.SIGINT)
            return real(t)
        s.eng.step = step
        _, out, err = self.chat(s, "q")
        self.assertEqual(out, "hel\n")
        self.assertIn("cancelled", err)
        self.assertFalse(s.dirty)


class ServerTest(unittest.TestCase):
    def start(self, reply="hello", **k):
        self.sess = session(reply, **k)
        self.srv = cli.Server("127.0.0.1", 0, quiet=True)
        self.srv.service = cli.Service(lambda: self.sess)
        srv = self.srv  # a test may start several
        t = threading.Thread(target=self.srv.serve_forever, kwargs=dict(poll_interval=0.02), daemon=True)
        t.start()
        self.err = io.StringIO()
        p = mock.patch.object(cli, "eprint", lambda *a, **k: print(*a, file=self.err))
        p.start()

        def stop():
            srv.shutdown()
            srv.server_close()
            srv.service.close()
            t.join(5)
            p.stop()
        self.addCleanup(stop)

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=20)
        try:
            b = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
            c.request(method, path, b, {"Content-Type": "application/json", **(headers or {})})
            r = c.getresponse()
            return r.status, r.read().decode(), r
        finally:
            c.close()

    def chat(self, content="hi", headers=None, **k):
        return self.req("POST", "/v1/chat/completions",
                        {"model": "fake", "messages": [{"role": "user", "content": content}], **k}, headers)

    def error(self, r, status, word=""):
        self.assertEqual(r[0], status, r[1])
        self.assertIn(word, json.loads(r[1])["error"]["message"])

    def test_jobs_api_and_mcp(self):
        from pockettitan import jobs as J
        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)
        p = mock.patch.dict(os.environ, {"POCKETTITAN_HOME": str(home)})
        p.start()
        self.addCleanup(p.stop)
        self.start("the big answer")
        self.srv.api_key = "k"
        url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.error(self.req("POST", "/v1/jobs", {"task": ""}, {"x-api-key": "k"}), 400, "task")
        self.error(self.req("POST", "/v1/jobs", {"task": "x"}), 401, "API key")
        # through the MCP server, as an agent app would
        src = home / "a.py"
        src.write_text("def g(): pass" + chr(10), encoding="utf-8")
        msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                 "params": {"name": "delegate_task", "arguments": {"task": "review", "files": [str(src)]}}}]
        out = io.StringIO()
        J.mcp_serve(J.Remote(url, "k"), io.StringIO(chr(10).join(json.dumps(m) for m in msgs)), out)
        rs = [json.loads(l) for l in out.getvalue().splitlines()]
        self.assertEqual([r["id"] for r in rs], [1, 2, 3])  # no reply to the notification
        self.assertEqual({t["name"] for t in rs[1]["result"]["tools"]}, {"delegate_task", "task_status", "task_result"})
        self.assertFalse(rs[2]["result"]["isError"])
        jid = rs[2]["result"]["content"][0]["text"].split("task ")[1].split(" ")[0]
        r = J.call_tool(J.Remote(url, "k"), "task_result", {"id": jid})
        self.assertIn("queued", r["content"][0]["text"])
        # the server's worker runs it between chats
        w = J.ServerWorker(self.srv.service.run_job, poll_s=0.05)
        self.addCleanup(w.close)
        for _ in range(200):
            if J.load(J.jobs_dir(), jid)["status"] == "done":
                break
            time.sleep(0.05)
        r = J.call_tool(J.Remote(url, "k"), "task_result", {"id": jid})
        self.assertEqual(r["content"][0]["text"].strip(), "the big answer")
        self.assertIn(b"def g(): pass", bytes(i for c in self.sess.eng.calls if c[0] == "prefill" for i in c[1] if i < 256))
        self.assertIn(jid, J.call_tool(J.Remote(url, "k"), "task_status", {})["content"][0]["text"])
        with self.assertRaises(RuntimeError):
            J.call_tool(J.Remote(url, "bad"), "task_status", {})
        self.assertEqual(self.req("GET", "/v1/jobs/../x", headers={"x-api-key": "k"})[0], 404)

    def test_api_key(self):
        self.start()
        self.srv.api_key = "s3cret"
        self.error(self.chat(), 401, "API key")
        self.error(self.chat(headers={"Authorization": "Bearer wrong"}), 401, "API key")
        self.assertEqual(self.chat(headers={"Authorization": "Bearer s3cret"})[0], 200)
        self.assertEqual(self.chat(headers={"x-api-key": "s3cret"})[0], 200)
        self.assertEqual(self.chat(headers={"Authorization": "Bearer wrong", "x-api-key": "s3cret"})[0], 200)
        self.assertEqual(self.req("GET", "/")[0], 200)  # the dashboard page needs no key

    def test_dashboard(self):
        self.start()
        st, b, r = self.req("GET", "/")
        self.assertEqual(st, 200)
        self.assertIn("text/html", r.getheader("Content-Type"))
        self.assertIn("PocketTitan", b)
        st, b, _ = self.req("GET", "/stats")
        d = json.loads(b)
        self.assertEqual((st, d["model"], d["live"]["phase"], d["history"], d["map"]), (200, "fake", "idle", [], None))
        self.assertIn("rss_gb", d["process"])
        # an engine with counters and tiers, as FastMoE has them
        eng = self.sess.eng
        eng.stats = dict(tokens=7, uses=70, hitA=10, hitB=50, missC=20, skipped=5)
        eng.file = type("F", (), {"bytes_read": 12345})()
        eng.L, eng.E, eng.k, eng.EB, eng.nA, eng.nB, eng.resident_gb = 2, 4, 2, 1000, 1, 2, 1.5
        eng.score, eng.loc = {(0, 1): 10.0, (1, 3): 1.0}, {(0, 1): ("A", 0), (1, 3): ("B", 0)}
        self.assertEqual(self.chat()[0], 200)
        d = json.loads(self.req("GET", "/stats?map=1")[1])
        self.assertEqual(d["engine"]["counters"]["tokens"], 7)
        self.assertEqual(d["engine"]["counters"]["ssd_bytes"], 12345)
        self.assertEqual(d["engine"]["config"]["slots_disk"], 5)
        self.assertEqual(d["engine"]["tiers"], {"A": 1, "B": 1})
        heat, tier = (list(base64.b64decode(d["map"][k])) for k in ("heat", "tier"))
        self.assertEqual(heat, [0, 255, 0, 0, 0, 0, 0, round(255 * math.log1p(1) / math.log1p(10))])
        self.assertEqual(tier, [0, 2, 0, 0, 0, 0, 0, 1])
        self.assertEqual([(h["tokens"], h["finish"]) for h in d["history"]], [(5, "stop")])
        self.assertGreaterEqual(d["history"][0]["total_s"], d["history"][0]["ttft_s"])
        self.assertEqual(d["live"]["phase"], "idle")

    def test_models(self):
        self.start()
        st, b, _ = self.req("GET", "/v1/models")
        self.assertEqual((st, json.loads(b)["data"][0]["id"]), (200, "fake"))
        self.assertEqual(self.req("GET", "/health")[0], 200)

    def test_completion(self):
        self.start("hello")
        st, b, _ = self.chat()
        d = json.loads(b)
        self.assertEqual((st, d["object"]), (200, "chat.completion"))
        self.assertEqual(d["choices"][0]["message"], {"role": "assistant", "content": "hello"})
        self.assertEqual(d["choices"][0]["finish_reason"], "stop")
        self.assertEqual(d["usage"]["completion_tokens"], 5)
        d = json.loads(self.chat(max_tokens=2)[1])
        self.assertEqual((d["choices"][0]["message"]["content"], d["choices"][0]["finish_reason"]), ("he", "length"))
        d = json.loads(self.chat([{"type": "text", "text": "hi"}], stop="l")[1])
        self.assertEqual(d["choices"][0]["message"]["content"], "he")

    @staticmethod
    def sse(body):
        return [x[6:] for x in body.split("\n\n") if x.startswith("data: ")]

    def test_stream(self):
        self.start("héllo")
        st, b, r = self.chat(stream=True, stream_options={"include_usage": True})
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", r.headers["Content-Type"])
        d = self.sse(b)
        self.assertEqual(d[-1], "[DONE]")
        c = [json.loads(x) for x in d[:-1]]
        self.assertEqual(c[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        self.assertEqual("".join(x["choices"][0]["delta"].get("content", "") for x in c[:-1]), "héllo")
        self.assertEqual(c[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual((c[-1]["choices"], c[-1]["usage"]["completion_tokens"]), ([], 6))
        self.assertEqual(len({x["id"] for x in c}), 1)

    def test_tokens_arrive_one_by_one(self):
        self.start("abcdefgh", delay=0.1)
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=20)
        self.addCleanup(c.close)
        c.request("POST", "/v1/chat/completions", json.dumps(
            {"messages": [{"role": "user", "content": "x"}], "stream": True}), {"Content-Type": "application/json"})
        r, times = c.getresponse(), []
        while line := r.readline():
            if b'"content": "' in line and b'"role"' not in line:
                times.append(time.monotonic())
        self.assertEqual(len(times), 8)
        self.assertGreater(times[-1] - times[0], 0.4)

    def test_invalid_requests(self):
        self.start()
        m = [{"role": "user", "content": "x"}]
        for bad, word in (([], "object"), ({}, "messages"), ({"messages": []}, "messages"), ({"messages": "x"}, "messages"),
                          ({"messages": [1]}, "role"), ({"messages": [{"role": "robot", "content": "x"}]}, "role"),
                          ({"messages": [{"role": "user"}]}, "content"), ({"messages": [{"role": "user", "content": 5}]}, "content"),
                          ({"messages": [{"role": "user", "content": [5]}]}, "type"),
                          ({"messages": [{"role": "user", "content": "\ud800"}]}, "Unicode"),
                          ({"messages": [{"role": "user", "content": "BAD"}]}, "template"),
                          *[({"messages": m, **x}, w) for x, w in (
                              ({"max_tokens": 0}, "max_tokens"), ({"max_tokens": -1}, "max_tokens"),
                              ({"max_tokens": "5"}, "max_tokens"), ({"max_tokens": True}, "max_tokens"),
                              ({"max_tokens": 1.5}, "max_tokens"), ({"max_completion_tokens": []}, "max_completion"),
                              ({"temperature": 3}, "temperature"),
                              ({"temperature": float("nan")}, "temperature"), ({"top_p": -1}, "top_p"),
                              ({"top_k": 1.5}, "top_k"), ({"seed": "a"}, "seed"), ({"stop": 5}, "stop"), ({"stop": [""]}, "stop"),
                              ({"stop": list("abcde")}, "stop"), ({"stream": "yes"}, "stream"), ({"stream": 1}, "stream"),
                              ({"stream_options": 1}, "stream_options"), ({"n": 2}, "n = 1"), ({"n": True}, "n must"),
                              ({"tools": [{}]}, "tool"), ({"logprobs": True}, "logprobs"),
                              ({"response_format": {"type": "xml"}}, "response_format"))]):
            with self.subTest(str(bad)):
                self.error(self.req("POST", "/v1/chat/completions", bad), 400, word)
        self.assertEqual(self.sess.eng.calls, [])  # nothing reached the engine
        self.assertEqual(self.req("POST", "/v1/chat/completions", {"messages": m, "model": "gpt-4"})[0], 200)  # any name
        self.error(self.req("POST", "/v1/chat/completions", b"{nope"), 400, "JSON")
        self.error(self.req("POST", "/v1/chat/completions", b"\xff\xfe"), 400, "JSON")
        self.error(self.req("POST", "/v1/chat/completions", b"[" * 100000), 400, "JSON")

    def test_context_overflow(self):
        self.start(max_ctx=64)
        for stream in (False, True):
            r = self.chat("y" * 100, stream=stream)
            self.error(r, 400, "does not fit")
            self.assertEqual(json.loads(r[1])["error"]["code"], "context_length_exceeded")

    def test_http_errors(self):
        self.start()
        self.error(self.req("GET", "/nope"), 404)
        self.error(self.req("POST", "/nope", {}), 404)
        self.error(self.req("GET", "/v1/chat/completions"), 405)
        self.error(self.req("POST", "/v1/models", {}), 405)
        self.error(self.req("DELETE", "/v1/models"), 501)
        with mock.patch.object(cli, "MAX_BODY", 1 << 20):  # the real limit (32 MiB) is too slow to send in a test
            self.error(self.req("POST", "/v1/chat/completions", b"x" * ((1 << 20) + 1)), 413)
        for h, st in (({"Content-Type": "text/plain"}, 415), ({"Host": "evil.example"}, 403), ({"Content-Length": "-5"}, 400),
                      ({"Content-Length": "9" * 30}, 413), ({"Transfer-Encoding": "chunked"}, 411)):
            with self.subTest(h):
                self.error(self.chat(headers=h), st)
        self.assertEqual(self.chat(headers={"Host": "localhost:1234"})[0], 200)

    def test_host_header(self):
        def ok(listen, *hosts):
            with mock.patch.object(cli.ThreadingHTTPServer, "__init__", lambda *a: None), \
                    mock.patch.object(cli.socket, "gethostname", lambda: "MyPC"), \
                    mock.patch.object(cli.socket, "getfqdn", lambda: "mypc.lan"):
                s = cli.Server(listen, 0)
            return [s.host_ok(h) for h in hosts]
        both = ("localhost", "LOCALHOST:8000", "127.0.0.1:8000", "[::1]:8000")
        lan = ("192.168.1.5:8000", "[fe80::1]:8000", "mypc:8000", "MyPC.local", "mypc.lan:8000")
        bad = ("evil.example", "evil.example:8000", "mypc.evil.example", "127.0.0.1.evil.example", "", "[evil]:8000")
        for listen in ("127.0.0.1", "localhost", "::1"):
            self.assertEqual(ok(listen, *both, *lan, *bad), [True] * 4 + [False] * 11, listen)
        for listen in ("0.0.0.0", "192.168.1.5"):
            self.assertEqual(ok(listen, *both, *lan, *bad), [True] * 9 + [False] * 6, listen)

    def test_engine_error_then_recovery(self):
        self.start("hello")
        self.sess.eng.fail_at = 1
        self.error(self.chat(), 500, "failed")
        self.assertIn("disk read failed", self.err.getvalue())
        self.assertEqual(json.loads(self.chat()[1])["choices"][0]["message"]["content"], "hello")
        self.sess.eng.fail_at = 1
        st, b, _ = self.chat("other", stream=True)
        d = self.sse(b)
        self.assertEqual(st, 200)
        self.assertIn("error", json.loads(d[-1]))
        self.assertNotIn("[DONE]", d)
        self.assertEqual(self.chat()[0], 200)

    def test_one_at_a_time_on_one_thread(self):
        self.start("hello", delay=0.01)
        out, ts = [], []
        for i in range(5):
            ts.append(threading.Thread(target=lambda i=i: out.append(self.chat(f"q{i}", stream=bool(i % 2)))))
        for t in ts:
            t.start()
        self.assertEqual(self.req("GET", "/v1/models")[0], 200)  # not blocked by the generations
        for t in ts:
            t.join(30)
        self.assertEqual([r[0] for r in out], [200] * 5)  # FakeEngine asserts there were no concurrent calls
        self.assertEqual(len(self.sess.eng.threads), 1)
        self.assertEqual(self.srv.service.active, 0)

    def test_queue_limit(self):
        self.start("hello", delay=0.05)
        with mock.patch.object(cli, "MAX_WAITING", 0):
            t = threading.Thread(target=self.chat)
            t.start()
            while not self.srv.service.active:
                time.sleep(0.005)
            self.error(self.chat(), 503)
            t.join(20)
        self.assertEqual(self.chat()[0], 200)

    def test_client_disconnect_stops_generation(self):
        for stream in (True, False):
            with self.subTest(stream=stream):
                self.start("x" * 400, delay=0.01)
                body = json.dumps({"messages": [{"role": "user", "content": "q"}], "stream": stream}).encode()
                c = socket.create_connection(self.srv.server_address)
                c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                          b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
                while not self.sess.eng.calls:
                    time.sleep(0.005)
                c.close()
                t0 = time.monotonic()
                while self.srv.service.active and time.monotonic() - t0 < 10:
                    time.sleep(0.01)
                self.assertEqual(self.srv.service.active, 0)
                self.assertLess(self.sess.eng.names().count("step"), 200)
                self.sess.eng.reply = list(b"ok")
                self.assertEqual(json.loads(self.chat()[1])["choices"][0]["message"]["content"], "ok")

    def test_keepalive_while_waiting(self):
        self.start("x" * 30, delay=0.02)
        with mock.patch.object(cli, "KEEPALIVE_S", 0.05):
            t = threading.Thread(target=self.chat)
            t.start()
            while not self.sess.eng.calls:
                time.sleep(0.005)
            st, b, _ = self.chat("second", stream=True)
            t.join(20)
        self.assertEqual(st, 200)
        self.assertIn(": waiting", b)
        self.assertTrue(b.endswith("data: [DONE]\n\n"))

    def test_port_in_use(self):
        self.start()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            p = mock.patch.object(cli, "eprint", lambda *a, **k: print(*a, file=err))
            with p, mock.patch.object(cli, "prepare", side_effect=AssertionError("must not load")):
                rc = cli.main(["serve", "-m", "x", "--port", str(self.srv.server_address[1])])
        self.assertEqual(rc, 2)
        self.assertIn("cannot listen", err.getvalue())

    def test_serve_command(self):
        self.assertEqual(args("serve", "-m", "x").host, "127.0.0.1")
        s = session("hello")
        with mock.patch.object(cli, "prepare", lambda a: s), contextlib.redirect_stderr(io.StringIO()) as err, \
                mock.patch.object(cli.Server, "serve_forever", side_effect=KeyboardInterrupt):
            self.assertEqual(cli.main(["serve", "-m", "x", "--port", "0", "--temperature", "0.5"]), 0)
            self.assertNotIn("warning", err.getvalue())
        self.assertEqual(s.defaults.temperature, 0.5)
        self.assertTrue(s.eng.closed)


class Packaging(unittest.TestCase):
    def test_c_source_is_packaged(self):
        import tomllib
        d = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(d["project"]["scripts"]["pockettitan"], "pockettitan.cli:main")
        pats = d["tool"]["setuptools"]["package-data"]["pockettitan"]
        self.assertTrue(any(list((ROOT / "pockettitan").glob(p)) for p in pats))
        self.assertEqual(d["project"]["dependencies"], [])


if __name__ == "__main__":
    unittest.main()


CALL = '<tool_call>\n{"name": "read", "arguments": {"path": "a.txt"}}\n</tool_call>'
TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}},
         {"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}}]


class AgentParts(unittest.TestCase):
    """pockettitan/agentapi.py: tool calls out of the text, Anthropic requests in."""

    def pieces(self, text, size):
        ts, out = agentapi.ToolStream({"read": {"properties": {"n": {"type": "integer"}, "s": {"type": "string"}}}}), []
        for i in range(0, len(text), size):
            out += ts.feed(text[i:i + size])
        return out + ts.finish(), ts

    def test_json_call_any_split(self):
        for size in (1, 3, 7, 1000):
            out, ts = self.pieces("Let me look.\n" + CALL, size)
            text = "".join(v for k, v in out if k == "text")
            calls = [v for k, v in out if k == "call"]
            self.assertEqual(text, "Let me look.\n")
            self.assertEqual([(c["name"], json.loads(c["arguments"])) for c in calls], [("read", {"path": "a.txt"})])

    def test_xml_call_typed(self):
        out, _ = self.pieces("<tool_call>\n<function=read>\n<parameter=n>\n5\n</parameter>\n<parameter=s>\n5\n"
                             "</parameter>\n</function>\n</tool_call>", 4)
        self.assertEqual(json.loads(out[0][1]["arguments"]), {"n": 5, "s": "5"})

    def test_bare_function_block(self):  # Qwen4: <tool_call> is a special token, gone from the decoded text
        for size in (1, 4, 100):
            out, _ = self.pieces("Sure.\n\n<function=read>\n<parameter=s>\nhi there\n</parameter>\n</function>\nDone", size)
            merged = []
            for k, v in out:
                if k == "text" and merged and merged[-1][0] == "text":
                    merged[-1] = ("text", merged[-1][1] + v)
                else:
                    merged.append((k, v if k == "text" else json.loads(v["arguments"])))
            self.assertEqual(merged, [("text", "Sure.\n\n"), ("call", {"s": "hi there"}), ("text", "Done")])

    def test_review_cases(self):
        # a forced call when <tool_call> is a special token dropped by decode: the call ends at </function>
        ts = agentapi.ToolStream({}, agentapi.forced_prefix("f", "xml"))
        out = ts.feed("<parameter=p>\n1\n</parameter>\n</function>") + ts.finish()
        self.assertEqual([(k, v["name"]) for k, v in out], [("call", "f")])
        # a parameter that itself contains </function>
        out, _ = self.pieces("<function=write>\n<parameter=s>\nuse </function> here\n</parameter>\n</function>", 3)
        self.assertEqual([json.loads(v["arguments"]) for k, v in out if k == "call"], [{"s": "use </function> here"}])
        # blank text before a first call is dropped whether it arrives in pieces or at once
        for size in (1, 100):
            out, _ = self.pieces("\n\n" + CALL, size)
            self.assertEqual([k for k, _ in out], ["call"])

    def test_two_calls_and_bad_ones(self):
        out, ts = self.pieces(CALL + "\n" + CALL, 5)
        self.assertEqual([k for k, _ in out], ["call", "call"])
        out, _ = self.pieces("<tool_call>not json</tool_call> and <tool_ca", 3)  # nothing is lost
        self.assertEqual("".join(v for _, v in out), "<tool_call>not json</tool_call> and <tool_ca")
        out, _ = self.pieces("a < b, <tool", 2)
        self.assertEqual("".join(v for _, v in out), "a < b, <tool")

    def test_forced_prefix(self):
        ts = agentapi.ToolStream({}, agentapi.forced_prefix("read", "json"))
        out = ts.feed('{"path": "x"}}\n</tool_call>') + ts.finish()
        self.assertEqual((out[0][1]["name"], json.loads(out[0][1]["arguments"])), ("read", {"path": "x"}))
        self.assertEqual(agentapi.forced_prefix(None, "json"), "")

    def test_stable_tool_order(self):
        a = [dict(t) for t in TOOLS]
        names = lambda ts: [t["function"]["name"] for t in ts]
        self.assertEqual(names(agentapi.stable_order(a)), ["read", "write"])
        self.assertEqual(names(agentapi.stable_order(a[::-1])), ["read", "write"])

    def test_billing_stamp(self):
        s1 = "x-anthropic-billing-header: cc_version=2.1.170.bf4; cc_entrypoint=sdk-cli; cch=b145e;\nYou are Claude Code."
        s2 = s1.replace("bf4", "a01").replace("b145e", "9z9z9")
        self.assertEqual(agentapi.pin_billing_stamp(s1), agentapi.pin_billing_stamp(s2))
        self.assertIn("You are Claude Code.", agentapi.pin_billing_stamp(s1))
        self.assertEqual(agentapi.pin_billing_stamp("plain"), "plain")

    def test_anthropic_request(self):
        d = {"max_tokens": 50, "system": [{"type": "text", "text": "S"}], "tools": [
            {"name": "read", "description": "r", "input_schema": {"type": "object"}}, {"type": "web_search_20250305", "name": "web_search"}],
             "tool_choice": {"type": "any"}, "stop_sequences": ["X"], "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "data"}]},
                                         {"type": "text", "text": "go on"}]}]}
        o = agentapi.anthropic_to_openai(d)
        self.assertEqual([m["role"] for m in o["messages"]], ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(o["messages"][2]["tool_calls"][0]["function"], {"name": "read", "arguments": {"path": "a"}})
        self.assertEqual(o["messages"][3], {"role": "tool", "tool_call_id": "toolu_1", "content": "data"})
        self.assertEqual(([t["function"]["name"] for t in o["tools"]], o["tool_choice"], o["stop"]), (["read"], "required", ["X"]))
        with self.assertRaises(agentapi.RequestError):
            agentapi.anthropic_to_openai({"messages": []})
        o = agentapi.anthropic_to_openai({"max_tokens": 5, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {}}, {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "image"}]}]}]})
        self.assertEqual([m["content"] for m in o["messages"]], [agentapi.OMITTED, agentapi.OMITTED])  # never a 400
        with self.assertRaises(agentapi.RequestError):
            agentapi.anthropic_to_openai({"max_tokens": 5, "messages": [{"role": "user", "content": ["text"]}]})


class AgentServer(unittest.TestCase):
    """Tool calls and the Anthropic API through the HTTP server."""
    start, req, chat = ServerTest.start, ServerTest.req, ServerTest.chat

    def prompt(self):
        return bytes(i for k, ids in self.sess.eng.calls if k == "prefill" for i in ids if i < 256)

    def sse(self, body):
        return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]

    def test_openai_tool_call(self):
        self.start("I will read it.\n" + CALL)
        msgs = [{"role": "user", "content": "read a.txt"}]
        st, body, _ = self.req("POST", "/v1/chat/completions", {"messages": msgs, "tools": TOOLS})
        d = json.loads(body)["choices"][0]
        self.assertEqual((st, d["finish_reason"], d["message"]["content"]), (200, "tool_calls", "I will read it.\n"))
        c = d["message"]["tool_calls"][0]
        self.assertEqual((c["type"], c["function"]["name"], json.loads(c["function"]["arguments"])), ("function", "read", {"path": "a.txt"}))
        self.assertTrue(self.prompt().startswith(b"tools:read,write"))  # the tools reached the template
        # the client sends the call and its result back
        msgs += [{"role": "assistant", "content": None, "tool_calls": [c]}, {"role": "tool", "tool_call_id": c["id"], "content": "abc"}]
        st, body, _ = self.req("POST", "/v1/chat/completions", {"messages": msgs, "tools": TOOLS, "stream": True})
        chunks = self.sse(body)
        calls = [tc for ch in chunks for tc in ch["choices"][0]["delta"].get("tool_calls", [])]
        self.assertEqual((st, calls[0]["index"], calls[0]["function"]["name"]), (200, 0, "read"))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_tool_choice_named(self):
        self.start('{"path": "b"}}\n</tool_call>')
        st, body, _ = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "tools": TOOLS,
                                                                "tool_choice": {"type": "function", "function": {"name": "read"}}})
        c = json.loads(body)["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual((c["name"], json.loads(c["arguments"])), ("read", {"path": "b"}))
        self.assertTrue(self.prompt().endswith(b'"arguments": '))  # the prompt ends with the forced start

    def test_tool_choice_none_and_no_tools(self):
        self.start(CALL)
        st, body, _ = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "tools": TOOLS,
                                                                "tool_choice": "none"})
        d = json.loads(body)["choices"][0]
        self.assertEqual((d["finish_reason"], d["message"]["content"]), ("stop", CALL))  # no tools: plain text

    def test_anthropic_messages(self):
        self.start("Reading.\n" + CALL)
        d = {"model": "claude-sonnet-x", "max_tokens": 100, "system": "S", "tools": [{"name": "read", "input_schema": {"type": "object"}}],
             "messages": [{"role": "user", "content": "read a.txt"}]}
        st, body, _ = self.req("POST", "/v1/messages", d, {"anthropic-version": "2023-06-01", "x-api-key": "k"})
        m = json.loads(body)
        self.assertEqual((st, m["type"], m["stop_reason"]), (200, "message", "tool_use"))
        self.assertEqual([b["type"] for b in m["content"]], ["text", "tool_use"])
        self.assertEqual((m["content"][1]["name"], m["content"][1]["input"]), ("read", {"path": "a.txt"}))
        self.assertTrue(m["content"][1]["id"].startswith("toolu_"))
        st, body, _ = self.req("POST", "/v1/messages", dict(d, stream=True))
        events = [line[7:] for line in body.splitlines() if line.startswith("event: ")]
        self.assertEqual(events[0], "message_start")
        self.assertEqual(events[-2:], ["message_delta", "message_stop"])
        data = self.sse(body)
        starts = [e["content_block"]["type"] for e in data if e["type"] == "content_block_start"]
        self.assertEqual(starts, ["text", "tool_use"])
        js = "".join(e["delta"]["partial_json"] for e in data if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta")
        self.assertEqual(json.loads(js), {"path": "a.txt"})
        self.assertEqual([e for e in data if e["type"] == "message_delta"][0]["delta"]["stop_reason"], "tool_use")

    def test_claude_code_shapes(self):  # a system message inside messages, extra top-level keys, ?beta=true
        self.start("ok")
        d = {"model": "x", "max_tokens": 32000, "stream": False, "metadata": {"user_id": "u"}, "thinking": {"type": "enabled",
             "budget_tokens": 1000}, "context_management": {}, "output_config": {},
             "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.311.ab1; cch=12345;"},
                        {"type": "text", "text": "You are an agent.", "cache_control": {"type": "ephemeral"}}],
             "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
                          {"role": "system", "content": [{"type": "text", "text": "# Environment"}]}]}
        st, body, _ = self.req("POST", "/v1/messages?beta=true", d)
        self.assertEqual((st, json.loads(body)["content"][0]["text"]), (200, "ok"), body)
        self.assertIn(b"user:# Environment", self.prompt())  # the late system message became a user turn

    def test_anthropic_count_and_errors(self):
        self.start()
        st, body, _ = self.req("POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((st, json.loads(body)["input_tokens"] > 0), (200, True))
        st, body, _ = self.req("POST", "/v1/messages", {"messages": [{"role": "user", "content": "hi"}]})
        e = json.loads(body)
        self.assertEqual((st, e["type"], e["error"]["type"]), (400, "error", "invalid_request_error"))

    def test_max_tokens_beyond_context_is_cut(self):
        self.start("y" * 200, max_ctx=64)
        st, body, _ = self.chat("hi", max_tokens=100000)
        self.assertEqual((st, json.loads(body)["choices"][0]["finish_reason"]), (200, "length"))

    # OpenAI Responses API (Codex CLI)
    RTOOLS = [{"type": "function", "name": "read", "parameters": {"type": "object"}},
              {"type": "custom", "name": "apply_patch", "description": "edit", "format": {"type": "grammar", "syntax": "lark", "definition": "start: x"}},
              {"type": "local_shell"}, {"type": "web_search"}]

    def events(self, body):
        names = [line[7:] for line in body.splitlines() if line.startswith("event: ")]
        data = self.sse(body)
        self.assertEqual(names, [e["type"] for e in data])
        self.assertEqual([e["sequence_number"] for e in data], list(range(len(data))))
        return data

    def test_responses_text(self):
        self.start("hello")
        d = {"model": "local", "instructions": "Be brief.", "input": "hi", "store": False, "max_output_tokens": 50,
             "reasoning": {"effort": "medium", "summary": "auto"}}
        st, body, _ = self.req("POST", "/v1/responses", d)
        r = json.loads(body)
        self.assertEqual((st, r["object"], r["status"], r["instructions"]), (200, "response", "completed", "Be brief."))
        self.assertEqual([(o["type"], o["role"], o["content"][0]["type"], o["content"][0]["text"]) for o in r["output"]],
                         [("message", "assistant", "output_text", "hello")])
        self.assertEqual((r["usage"]["output_tokens"], r["usage"]["total_tokens"] > 5), (5, True))
        self.assertTrue(self.prompt().startswith(b"system:Be brief.user:hi"))  # instructions -> the system message
        st, body, r = self.req("POST", "/v1/responses", dict(d, input=[{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}], stream=True))
        self.assertIn("text/event-stream", r.headers["Content-Type"])
        ev = self.events(body)
        self.assertEqual([e["type"] for e in ev[:4]], ["response.created", "response.in_progress",
                                                       "response.output_item.added", "response.content_part.added"])
        self.assertEqual([e["type"] for e in ev[-4:]], ["response.output_text.done", "response.content_part.done",
                                                        "response.output_item.done", "response.completed"])
        self.assertEqual("".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta"), "hello")
        self.assertEqual(ev[-1]["response"]["output"][0]["content"][0]["text"], "hello")
        self.assertEqual(len({e["response"]["id"] for e in ev if "response" in e}), 1)

    def test_responses_function_call_round_trip(self):
        self.start("Reading.\n" + CALL)
        inp = [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "D"}]},
               {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "read a.txt"}]}]
        d = {"model": "local", "instructions": "S", "input": inp, "tools": self.RTOOLS, "tool_choice": "auto", "stream": True}
        st, body, _ = self.req("POST", "/v1/responses", d)
        ev = self.events(body)
        self.assertEqual(ev[-1]["type"], "response.completed")
        out = ev[-1]["response"]["output"]
        self.assertEqual([o["type"] for o in out], ["message", "function_call"])
        fc = out[1]
        self.assertEqual((fc["name"], json.loads(fc["arguments"])), ("read", {"path": "a.txt"}))
        args = [e for e in ev if e["type"] == "response.function_call_arguments.done"]
        self.assertEqual((args[0]["arguments"], args[0]["item_id"]), (fc["arguments"], fc["id"]))
        p = self.prompt()
        self.assertTrue(p.startswith(b"tools:read,apply_patch,local_shell"), p[:60])  # web_search dropped
        self.assertIn(b"system:Suser:D", p)  # developer after instructions: a user turn
        # the next turn: the call and its output come back
        inp += [{"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "think"}]},
                out[0], {"type": "function_call", "call_id": fc["call_id"], "name": "read", "arguments": fc["arguments"]},
                {"type": "function_call_output", "call_id": fc["call_id"], "output": "abc"}]
        self.sess.eng.calls.clear()
        st, body, _ = self.req("POST", "/v1/responses", dict(d, input=inp, stream=False))
        self.assertEqual(st, 200, body)
        p = self.prompt()
        self.assertIn(b'assistant:Reading.\n{"name": "read", "arguments": {"path": "a.txt"}}', p)
        self.assertIn(b"tool:abc", p)

    def test_responses_codex_tools(self):
        o, meta = agentapi.responses_to_openai({"input": [
            {"type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": "*** Begin Patch"},
            {"type": "custom_tool_call_output", "call_id": "c1", "output": "done"},
            {"type": "local_shell_call", "call_id": "c2", "action": {"type": "exec", "command": ["ls"], "working_directory": "/w"}},
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "a"}]}],
            "tools": self.RTOOLS, "tool_choice": {"type": "custom", "name": "apply_patch"}, "text": {"format": {"type": "json_object"}}})
        self.assertEqual([m["role"] for m in o["messages"]], ["assistant", "tool", "assistant", "tool"])
        self.assertEqual(o["messages"][0]["tool_calls"][0]["function"], {"name": "apply_patch", "arguments": {"input": "*** Begin Patch"}})
        self.assertEqual(o["messages"][2]["tool_calls"][0]["function"]["arguments"], {"command": ["ls"], "workdir": "/w"})
        self.assertEqual((o["messages"][3]["content"], o["tool_choice"], o["response_format"]), ("a", {"function": {"name": "apply_patch"}}, {"type": "json_object"}))
        self.assertEqual(meta["kinds"], {"read": "function", "apply_patch": "custom", "local_shell": "local_shell"})
        self.assertIn("start: x", o["tools"][1]["function"]["parameters"]["properties"]["input"]["description"])
        rt = agentapi.ResponseTurn(meta, "m")
        ev = rt.feed(("call", {"id": "call_1", "name": "apply_patch", "arguments": '{"input": "P"}'}))
        ev += rt.feed(("call", {"id": "call_2", "name": "local_shell", "arguments": '{"command": ["ls", "-a"], "timeout_ms": 5}'}))
        self.assertIn("response.custom_tool_call_input.delta", [e["type"] for e in ev])
        self.assertEqual([(o["type"], o["call_id"]) for o in rt.response["output"]], [("custom_tool_call", "call_1"), ("local_shell_call", "call_2")])
        self.assertEqual((rt.response["output"][0]["input"], rt.response["output"][1]["action"]),
                         ("P", {"type": "exec", "command": ["ls", "-a"], "env": {}, "timeout_ms": 5}))

    def test_responses_errors_and_length(self):
        self.start("y" * 40)
        st, body, _ = self.req("POST", "/v1/responses", {"input": "hi", "previous_response_id": "resp_1"})
        e = json.loads(body)["error"]
        self.assertEqual((st, e["type"]), (400, "invalid_request_error"))
        self.assertIn("whole conversation", e["message"])
        st, body, _ = self.req("POST", "/v1/responses", {"input": []})
        self.assertEqual(st, 400)
        st, body, _ = self.req("GET", "/v1/responses")
        self.assertEqual(st, 405)
        st, body, _ = self.req("POST", "/v1/responses", {"input": "hi", "max_output_tokens": 3, "stream": True})
        ev = self.events(body)
        self.assertEqual((ev[-1]["type"], ev[-1]["response"]["incomplete_details"]), ("response.incomplete", {"reason": "max_output_tokens"}))


class Recurrent(FakeEngine):
    """An engine with recurrent layers: no rewind, but snapshots of its state (Qwen3-Next)."""

    def snapshot(self):
        self.calls.append(("snapshot", []))
        return list(self.state)

    def restore(self, snap):
        self.calls.append(("restore", []))
        self.state = list(snap)


class Saving(Recurrent):
    """Recurrent plus the prefix files of pockettitan/promptstore.py (its state as JSON)."""

    def prefix_bytes(self, n):
        return 100

    def save_prefix(self, f, n):
        assert len(self.state) == n
        self.calls.append(("save", []))
        Path(f).write_text(json.dumps(self.state))

    def load_prefix(self, f, n):
        self.calls.append(("load", []))
        self.state = json.loads(Path(f).read_text())
        return len(self.state) == n


class PromptStoreTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def session(self, tag="t"):
        class Tok(FakeTok):
            def encode(self, text, add_special_tokens=False):
                return [250] if text == "<|im_start|>" else list(text.encode())
        store = promptstore.PromptStore(self.dir.name, tag, keep=2)
        return g.Session(Saving("ok"), Tok(), 8192, {EOS}, chunk=64, model_id="fake", store=store)

    def prompt(self, sys_len=2100, user=(1, 2, 3), tail=(250, 9, 9)):
        return [250] + [7] * sys_len + [250] + list(user) + list(tail)

    def test_saved_once_then_loaded_by_a_new_session(self):
        p1 = self.prompt()
        s1 = self.session()
        text, r = collect(s1, p1)
        self.assertEqual((text, r.reused_tokens, s1.eng.names().count("save")), ("ok", 0, 1))
        b = promptstore.boundary(p1, 250)
        self.assertEqual(b, 2101)
        # a new server (new session) with another first user message: the instructions are not read again
        s2 = self.session()
        p2 = self.prompt(user=(4, 5, 6, 7))
        text, r = collect(s2, p2)
        self.assertEqual((text, r.reused_tokens), ("ok", b))
        self.assertIn("load", s2.eng.names())
        self.assertEqual(s2.eng.state[:len(p2)], p2)  # the engine holds exactly the new prompt, then the answer
        self.assertEqual(sum(len(x) for n, x in s2.eng.calls if n == "prefill"), len(p2) - b)
        self.assertNotIn("save", s2.eng.names())

    def test_no_match_for_other_settings_or_other_text_or_short_prompts(self):
        collect(self.session(), self.prompt())
        for s, p in ((self.session(tag="other"), self.prompt()), (self.session(), self.prompt(sys_len=2101)),
                     (self.session(), self.prompt(sys_len=100))):
            text, r = collect(s, p)
            self.assertEqual((text, r.reused_tokens, "load" in s.eng.names()), ("ok", 0, False))
        self.assertEqual(len(list(Path(self.dir.name).glob("*.json"))), 2)  # keep=2: the oldest file went

    def test_unreadable_file_reads_the_prompt(self):
        collect(self.session(), self.prompt())
        for f in Path(self.dir.name).glob("*.state"):
            f.write_text("garbage")
        s = self.session()
        text, r = collect(s, self.prompt())
        self.assertEqual((text, r.reused_tokens), ("ok", 0))
        self.assertEqual(s.eng.state[:len(self.prompt())], self.prompt())  # read in full from a clean state

    def test_low_disk_saves_nothing(self):
        st = promptstore.PromptStore(self.dir.name, "t", spare_gb=1e9)
        s = g.Session(Saving("ok"), self.session().tok, 8192, {EOS}, chunk=64, model_id="fake", store=st)
        collect(s, self.prompt())
        self.assertEqual(list(Path(self.dir.name).glob("*")), [])


class CheckpointsAtTurnStart(unittest.TestCase):
    def test_cut_at_the_generation_prompt(self):
        class Tok(FakeTok):
            def encode(self, text, add_special_tokens=False):
                return [250] if text == "<|im_start|>" else list(text.encode())
        s = g.Session(Recurrent("ok"), Tok(), 2048, {EOS}, chunk=4, model_id="fake")
        p1 = list(range(1, 90)) + [250, 1, 2, 3]  # ... <|im_start|> assistant \n <think>
        collect(s, p1)
        self.assertEqual([c["pos"] for c in s.ckpts], [89])  # at the <|im_start|>, not before the last token


class Checkpoints(unittest.TestCase):
    def test_next_turn_restarts_from_the_prompt_end(self):
        s = g.Session(Recurrent("ok"), FakeTok(), 2048, {EOS}, chunk=4, model_id="fake")
        p1 = list(range(1, 101))
        text, r = collect(s, p1)
        self.assertEqual((text, [c["pos"] for c in s.ckpts]), ("ok", [99]))
        # the agent's next turn: the same first 99 tokens, then a different last token and more
        p2 = p1[:99] + [7] * 30
        s.eng.calls.clear()
        text, r = collect(s, p2)
        self.assertEqual((r.reused_tokens, s.eng.names()[0]), (99, "restore"))
        self.assertEqual(s.eng.state[:len(p2)], p2)  # the engine's state is exactly the new prompt (then the answer)
        self.assertEqual([c["pos"] for c in s.ckpts], [99, 128])
        # a prompt that shares nothing: everything is read again and the checkpoints go
        s.eng.calls.clear()
        text, r = collect(s, [5] * 80)
        self.assertEqual((r.reused_tokens, s.eng.names()[0], [c["pos"] for c in s.ckpts]), (0, "reset", [79]))

    def test_short_prompts_and_limit(self):
        s = g.Session(Recurrent("ok"), FakeTok(), 2048, {EOS}, chunk=4, model_id="fake")
        collect(s, list(range(1, 20)))
        self.assertEqual(s.ckpts, [])  # too short to be worth a copy
        base = list(range(1, 70))
        for k in range(4):  # one conversation growing: at most CKPT_MAX copies kept
            base = base + [200 + k] * 10
            collect(s, base)
        self.assertEqual(len(s.ckpts), g.CKPT_MAX)
