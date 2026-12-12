import io
import re
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from pockettitan import chatui as ui


class Markdown(unittest.TestCase):
    def render(self, chunks, enabled=True):
        stream = io.StringIO()
        with redirect_stdout(stream), patch.object(ui, "ansi_ok", return_value=enabled):
            writer = ui.AnswerWriter()
            for chunk in chunks:
                writer.write(chunk)
            writer.finish()
        return stream.getvalue()

    def test_chunk_boundaries(self):
        src = "## Title\n1. **Energia** and *wind*\n- **世界** 🙂\n* Cold\n2 * 3 and 2**3\n"
        expected = "Title\n1. Energia and wind\n• 世界 🙂\n• Cold\n2 * 3 and 2**3\n"
        for chunks in [[src], list(src)] + [[src[:i], src[i:]] for i in range(len(src))]:
            result = self.render(chunks)
            self.assertIn(ui.BOLD, result)
            self.assertIn("\x1b[3m", result)
            self.assertEqual(re.sub(r"\x1b\[\d+m", "", result), expected)
        self.assertEqual(self.render(src, False), src)

    def test_warning_spacing_across_tokens(self):
        for color in (True, False):
            for src in ("⚠️Text", "⚠️ Text", "⚠Text", "⚠ Text"):
                stream = io.StringIO()
                with redirect_stdout(stream), patch.object(stream, "isatty", return_value=True), \
                        patch.object(ui, "ansi_ok", return_value=color):
                    writer = ui.AnswerWriter()
                    for c in src:
                        writer.write(c)
                    writer.finish()
                self.assertEqual(stream.getvalue().replace("\ufe0f", ""), "⚠ Text")

    def test_streaming_links(self):
        url = "https://www.corley.it/team.html"
        src = f"[team]({url})"
        with patch.dict("os.environ", TERM_PROGRAM="Apple_Terminal"):
            for i in range(len(src)+1):
                self.assertEqual(self.render([src[:i], src[i:]]), url)
            self.assertEqual(self.render(list(src)), url)
            self.assertEqual(self.render(src, False), src)
            self.assertEqual(src, self.render("`"+src+"`").replace(ui.CYAN, "").replace(ui.RESET, ""))
            for literal in (src[:-1], "[x](file:///tmp/a)", "[x](javascript:alert())"):
                self.assertEqual(self.render(list(literal)), literal)
        with patch.dict("os.environ", TERM_PROGRAM="iTerm.app"):
            self.assertEqual(self.render(list(src)), f"\x1b]8;;{url}\x1b\\team · www.corley.it\x1b]8;;\x1b\\")

    def test_disk_stats_use_engine_file_counter(self):
        from types import SimpleNamespace as NS
        engine = NS(stats=dict(uses=0, tokens=0), file=NS(bytes_read=300))
        sess = NS(eng=NS(e=engine), max_ctx=2048)
        before = ui.counters(sess)
        engine.stats.update(tokens=2, uses=4, hitB=2)
        engine.file.bytes_read += 200_000_000
        with patch.object(ui, "machine", return_value={}):
            def render():
                return ui.stats(sess, ui.Style(io.StringIO()), None, before, ui.counters(sess), 2)
            self.assertIn("100.0 MB read per token", render())
            del engine.file
            self.assertNotIn("MB read per token", render())

    def test_startup(self):
        st = ui.Style(io.StringIO())
        self.assertEqual(st.startup("model", "mlx"), "PocketTitan / model")
        st.on = True
        with patch.dict("os.environ", {"TERM": "xterm-256color", "TERM_PROGRAM": "Apple_Terminal"}, clear=True):
            banner = st.startup("Qwen", "mlx")
            self.assertIn("P O C K E T", banner)
            self.assertIn("MLX · Metal", banner)
            self.assertNotIn("1337;", banner)
            with patch.dict("os.environ", TERM_PROGRAM="iTerm.app"):
                self.assertIn("1337;File=", st.startup("Qwen", "mlx"))
                with patch.dict("os.environ", TMUX="1"):
                    self.assertNotIn("1337;", st.startup("Qwen", "mlx"))
            with patch.object(st, "width", return_value=32):
                self.assertEqual(st.startup("Qwen", "mlx"), "PocketTitan / Qwen")

    def test_globs(self):
        self.assertEqual(self.render("Use *.txt or *.md"), "Use *.txt or *.md")

    def test_literal_code(self):
        src = "```python\nx = 2 ** 3\n# **literal**\n```\n"
        self.assertEqual(self.render(src), src)
        self.assertEqual(self.render("`a**b`").replace(ui.CYAN, "").replace(ui.RESET, ""), "a**b")

    def test_progress(self):
        stream = io.StringIO()
        with redirect_stdout(stream), patch.object(ui, "ansi_ok", return_value=True):
            writer = ui.AnswerWriter()
            writer.write("**Fast")
            self.assertEqual(stream.getvalue(), ui.BOLD + "Fast" + ui.RESET)
            writer.write("**")
            writer.finish()
            self.assertNotIn("*", stream.getvalue())


class TerminalLayout(unittest.TestCase):
    def test_stats_keep_every_metric(self):
        metrics = ["5.1 tokens/s", "3.9 GB RAM", "33 s", "thought 3 s", "chat 3 % full"]
        for width in (40, 80, 160):
            with patch.object(ui.Style, "width", return_value=width):
                st = ui.Style(io.StringIO())
                output = st.summary(" · ".join(metrics))
                self.assertTrue(output.startswith("[Stats]"))
                self.assertTrue(all(len(line) <= width for line in output.splitlines()))
                for metric in metrics:
                    self.assertIn(metric, output)
                self.assertIn("/thinking show|hide", ui.help_text(st))
                self.assertEqual(st.section("Answer"), "[Answer]")
                self.assertEqual(st.section("You"), "[You]")


class ChatWarningsTest(unittest.TestCase):
    def test_warning_icon_and_spacing_without_color(self):
        self.assertEqual(ui.warn_line(ui.Style(io.StringIO()), "Alert"), "⚠️  Alert")

    @patch.object(ui, "machine", return_value={})
    def test_warn_once_until_recovery(self, machine):
        alerts = ui.ChatWarnings()
        low, high = (0, 0), (ui.SWAP_IN_WARN, 0)
        self.assertFalse(alerts.update(10, 100, low, (1, 0)))
        self.assertIn("swap", alerts.update(10, 100, low, high)[0])
        self.assertEqual(alerts.update(10, 100, low, high), [])
        self.assertIn("85%", alerts.update(85, 100, low, high)[0])
        self.assertFalse(alerts.update(86, 100, high, high))
        self.assertEqual(len(alerts.update(87, 100, low, high)), 1)
        machine.return_value = {"thermal": "warm"}
        self.assertIn("warm", alerts.update(10, 100, None, None)[0])
        machine.return_value = {"thermal": "hot"}
        self.assertIn("hot", alerts.update(10, 100, None, None)[0])
