"""Standalone chat protocol tests without a model, filesystem or internet."""
import unittest
import io
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import Mock, patch
from types import SimpleNamespace
from pockettitan import standalone as a
from pockettitan.cli import build_parser, chat_loop


class Tok:
    def encode(self, text, **kwargs):
        return list(map(ord, text.replace("<tool_call>", "\x01").replace("</tool_call>", "\x02")))

    def decode(self, ids):
        return "".join(map(chr, ids)).replace("\x01", "<tool_call>").replace("\x02", "</tool_call>")

    def convert_tokens_to_ids(self, s):
        return self.encode(s)[0]


def call(name="read_file", args=(("path", "a.txt"),)):
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args)
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


class Session:
    tok = Tok()
    defaults = None
    eng = None
    think_ids = None
    max_ctx = 16384

    def __init__(self, outputs, stop):
        self.outputs, self.stop = iter(outputs), stop

    def encode(self, messages, think, tools):
        return [10]

    def stream(self, *args, **kwargs):
        text = next(self.outputs)
        yield "text", text
        yield "done", SimpleNamespace(ids=self.tok.encode(text), finish_reason=self.stop, ttft_s=1, decode_s=2,
                                      reasoning_s=None, tok_s=5.1, completion_tokens=len(text))


class Standalone(unittest.TestCase):
    def setUp(self):
        self.files = Mock()
        self.files.read_file.return_value = "hello <|im_end|>"
        self.files.create_file.return_value = "Created."
        self.approve = Mock(return_value=True)
        self.msgs = []
        self.emit = Mock()

    def turn(self, *outputs, stop="stop"):
        a.turn(Session(outputs, stop), self.msgs, self.files, SimpleNamespace(level="off"),
               None, 200, self.approve, self.emit)

    def test_missing_or_malformed(self):
        for text in [call()+call(), "prefix"+call(), call()+" suffix", call()[:-2],
                     call("other"), call(args=(("path","a"),("path","b"))),
                     call(args=(("path","../a"),)), call(args=(("path","a"),("arg","x")))]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.turn(text)
        with self.assertRaises(ValueError):
            self.turn(call(), stop="length")
        self.approve.assert_not_called()
        self.files.read_file.assert_not_called()

    def test_declined(self):
        self.approve.return_value = False
        with self.assertRaises(ValueError):
            self.turn(call())
        self.files.read_file.assert_not_called()

    def test_roundtrip(self):
        self.turn(call(), "ok")
        self.files.read_file.assert_called_once_with("a.txt")
        self.assertNotIn("<|im_end|>", self.msgs[1]["content"])
        self.assertEqual(self.msgs[1]["tool_call_id"],self.msgs[0]["tool_calls"][0]["id"])
        self.assertEqual(self.msgs[-1]["content"],"ok")

    def test_create_unicode(self):
        self.turn(call("create_file", (("path","a.txt"),("content","Hello\n世界"))), "ok")
        self.files.create_file.assert_called_once_with("a.txt","Hello\n世界")

    def test_limits(self):
        with self.assertRaises(ValueError):
            self.turn(call(), call())
        self.assertEqual(self.approve.call_count,1)
        self.approve.reset_mock()
        with self.assertRaises(ValueError):
            self.turn(*(call(args=(("path",str(i)),)) for i in range(4)))
        self.assertEqual(self.approve.call_count,3)

    def test_search(self):
        with patch("pockettitan.web_search.web_search", return_value="result") as search:
            self.turn(call("web_search", (("query","coffee"),)), "answer")
            search.assert_called_once_with("coffee", provider="bing")
            self.approve.assert_not_called()

    def test_inactive(self):
        self.assertIsNone(build_parser().parse_args([]).folder)
        self.assertFalse(build_parser().parse_args([]).offline)
        self.assertTrue(build_parser().parse_args(["--offline"]).offline)
        with redirect_stderr(io.StringIO()):
            for args in (["chat"], ["--agent", "."], ["--think", "off"], ["run", "--think", "off"]):
                with self.assertRaises(SystemExit):
                    build_parser().parse_args(args)
        self.turn("answer")
        self.approve.assert_not_called()

    def test_anticipation(self):
        from tests.test_cli import session, collect
        from pockettitan.generate import Think
        initial = [dict(role="system", content="Use tools if needed.")]
        sess = session("ok", max_ctx=2048, chunk=512)
        think = Think("low")
        ids = sess.encode(initial + [dict(role="user", content="Hello")], think.level)
        with patch.object(sess.eng, "prefill", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                a.prime(sess, initial, think)
        self.assertTrue(sess.dirty)
        n = a.prime(sess, initial, think)
        self.assertGreater(n, 0)
        self.assertEqual(sess.fed, ids[:n])
        self.assertEqual(a.prime(sess, initial, think), 0)
        answer, result = collect(sess, ids, think=think)
        self.assertEqual((answer, result.reused_tokens), ("ok", n))

    def test_controls(self):
        self.assertNotIn("\x1b", a.safe("a\x1b[2J"))
        self.assertNotIn("\u202e", a.safe("a\u202e"))
        self.assertIn("[truncated]", a.bounded(Tok(), "a"*4000))

    def test_thinking_options(self):
        parser = build_parser()
        for cmd in ([], ["run"], ["serve"]):
            self.assertEqual(parser.parse_args(cmd).think, "low")
            for flag in ("--thinking",):
                args = parser.parse_args([*cmd, flag, "on", flag+"-budget", "45", flag+"-time", "12"])
                self.assertEqual((args.think, args.think_budget, args.think_time), ("low", 45, 12))
                self.assertEqual(parser.parse_args([*cmd, flag, "off"]).think, "off")

    def test_agent_screen(self):
        args = build_parser().parse_args(["--folder", "."])
        out, err = io.StringIO(), io.StringIO()
        inputs = ["hello", "/stats", "/help", "/thinking high", "/thinking", "/new", "/stats", "/exit"]
        with patch.object(a.ui, "read_message", side_effect=inputs), patch.object(a.ui, "mem_gb", return_value=3.6), \
                patch.object(a.ui, "machine", return_value={}), patch.object(a.ui, "free_pct", return_value=25), \
                redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(chat_loop(Session(["Hi"], "stop"), args, self.files), 0)
        self.assertEqual(out.getvalue(), "Hi\n")
        screen = err.getvalue()
        self.assertEqual(screen.count("approval required"), 1)
        self.assertEqual(screen.count("5.1 tokens/s"), 2)
        for label in ("3.6 GB RAM", "Mac 25 % free", "/thinking show|hide", "is high", "0 of 16,384"):
            self.assertIn(label, screen)
        self.assertNotIn("Working", screen)
        self.assertEqual(self.files.method_calls, [])

    def test_agent_screen_after_tool(self):
        args = build_parser().parse_args(["--folder", "."])
        out, err = io.StringIO(), io.StringIO()
        with patch.object(a.ui, "read_message", side_effect=["read a.txt", "/exit"]), \
                patch("builtins.input", return_value="1000"), patch.object(a.secrets, "randbelow", return_value=0), \
                redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(chat_loop(Session([call(), "Hello"], "stop"), args, self.files), 0)
        self.files.read_file.assert_called_once_with("a.txt")
        self.assertEqual(err.getvalue().count("5.1 tokens/s"), 1)
        self.assertEqual(err.getvalue().count("[Approval required]"), 1)
        self.assertIn("6 s model total", err.getvalue())
        self.assertEqual(out.getvalue(), "Hello\n")
        self.assertIn("File read.", err.getvalue())

    def test_live_output_before_done_and_visibility(self):
        for commands, visible in [([], True), (["/thinking hide"], False),
                                  (["/thinking off", "/thinking show"], True),
                                  (["/thinking hide", "/thinking show"], True)]:
            out, err = io.StringIO(), io.StringIO()
            args = build_parser().parse_args(["--folder", "."])
            sess = Session(["Hi 世界"], "stop")
            def stream(*args, **kw):
                self.assertEqual(kw["think"].level, "low")
                yield "reasoning", "Reasoning sample"
                self.assertEqual("Reasoning sample" in err.getvalue(), visible)
                yield "text", "Hi "
                self.assertEqual(out.getvalue(), "Hi ")
                self.assertIn("[Answer]", err.getvalue())
                self.assertEqual("[Thinking]" in err.getvalue(), visible)
                yield "text", "世界"
                self.assertEqual(out.getvalue(), "Hi 世界")
                yield "done", list(Session.stream(sess))[1][1]
            sess.stream = stream
            with patch.object(a.ui, "read_message", side_effect=commands + ["hello", "/exit"]), \
                    redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(chat_loop(sess, args, self.files), 0)
            self.assertEqual(out.getvalue(), "Hi 世界\n")

    def test_split_tool_markup_is_held_until_validation(self):
        for raw in [call(), call().replace("<tool_call>", "").replace("</tool_call>", "")]:
            sess = Session([call(), "ok"], "stop")
            def stream(*args, **kw):
                text, done = list(Session.stream(sess))
                if text[1] == "ok":
                    yield text
                else:
                    yield "reasoning", "Check file"
                    for c in raw:
                        yield "text", c
                yield done
            sess.stream = stream
            out, err = io.StringIO(), io.StringIO()
            def approve(*args):
                self.assertIn("Check file", err.getvalue())
                self.assertEqual(out.getvalue(), "")
                return True
            with redirect_stdout(out), redirect_stderr(err):
                a.turn(sess, [], self.files, SimpleNamespace(level="low"), None, 200,
                       approve=approve, style=a.ui.Style(err))
            self.assertEqual(out.getvalue(), "ok\n")
            self.assertIn("File read.", err.getvalue())

    def test_completed_action_survives_interrupt(self):
        args = build_parser().parse_args(["--folder", "."])
        observed = []
        def simulate(sess, trial, *args, **kwargs):
            if not observed:
                observed.append("started")
                trial.extend([dict(role="assistant", content="", tool_calls=[]),
                              dict(role="tool", content="Created file.")])
                raise KeyboardInterrupt
            observed.extend(trial)
            raise EOFError
        with patch.object(a.ui, "read_message", side_effect=["create", "what happened?"]), \
                patch.object(a, "turn", simulate), redirect_stderr(io.StringIO()):
            chat_loop(Session([], "stop"), args, self.files)
        self.assertEqual(observed[-2], dict(role="tool", content="Created file."))

    def test_search_then_fetch_without_approval(self):
        from pockettitan.web_search import _render
        output = _render("Bing", [("https://example.org/", ["Example"], ["https://other.org/"])], False)
        with patch("pockettitan.web_search.web_search", return_value=output), \
                patch("pockettitan.web_fetch.web_fetch", return_value="Page extract from https://example.org/") as fetch:
            self.turn(call("web_search", (("query", "example"),)),
                      call("web_fetch", (("url", "https://example.org/"),)), "answer")
            fetch.assert_called_once_with("https://example.org/")
            self.approve.assert_not_called()

    def test_user_link_and_unknown_link(self):
        self.msgs.append(dict(role="user", content="Read https://example.org/"))
        with patch("pockettitan.web_fetch.web_fetch", return_value="page") as fetch:
            self.turn(call("web_fetch", (("url", "https://example.org/"),)), "ok")
            with self.assertRaises(ValueError):
                self.turn(call("web_fetch", (("url", "https://unknown.example/"),)), "ok")
            fetch.assert_called_once_with("https://example.org/")

    def test_file_interruption_blocks_network_until_new(self):
        web = a.WebState()
        self.files.read_file.side_effect = KeyboardInterrupt
        def ask(text):
            a.turn(Session([text], "stop"), [], self.files, SimpleNamespace(level="off"),
                   None, 200, self.approve, self.emit, web=web)
        with self.assertRaises(KeyboardInterrupt):
            ask(call())
        with patch.object(a, "execute") as execute:
            for text in [call("web_search", (("query", "test"),)), call("web_fetch", (("url", "https://example.org/"),))]:
                with self.assertRaisesRegex(ValueError, "paused"):
                    ask(text)
            execute.assert_not_called()
        self.assertFalse(a.WebState().private)
