"""Guided setup without any real downloads or system changes."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import setup_model as sm


class GuidedSetup(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = self.home / "models"
        self.model = self.base / sm.MODEL
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.object(sm, "CLI", self.home / "pockettitan"))
        (self.home / "hf").touch()
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.display = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.output_tty = self.enterContext(patch.object(self.display, "isatty", return_value=True))
        self.tty = self.enterContext(patch.object(sm.sys.stdin, "isatty", return_value=True))
        self.answer = self.enterContext(patch("builtins.input", return_value="y"))
        self.disk = self.enterContext(patch.object(sm.shutil, "disk_usage"))
        self.disk.return_value.free = 40_000_000_000
        self.run = self.enterContext(patch.object(sm.subprocess, "run", side_effect=self.fake))

    def fake(self, cmd, check):
        self.assertTrue(check)
        if cmd[1] == "download":
            folder = Path(cmd[-1])
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                (folder / name).write_text("{}")
        elif cmd[1].endswith("gguf_fetch.py"):
            target = Path(cmd[4]) / cmd[3]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
            Path(str(target) + ".ranges.json").write_text("[]")

    def test_confirm_once_then_reuse(self):
        sm.setup()
        self.answer.assert_called_once()
        commands = [c.args[0] for c in self.run.call_args_list]
        self.assertEqual(len(commands), 6)
        self.assertEqual([cmd[6] for cmd in commands[1:4]], [x[2] for x in sm.PARTS])
        self.assertTrue(all(c[-2:] == ["--reserve-gb", "3"] for c in commands[1:4]))
        self.assertEqual(commands[4][3:7], ["--include", "*.json", "*.jinja", "*.txt"])
        self.assertEqual(commands[5][1:], ["doctor", "--model", str(self.model), "--disk-test"])
        manifest = json.loads((self.model / "gsq.json").read_text())
        for key, file in (("gguf", sm.WEIGHTS), ("ngram_gguf", sm.NGRAM)):
            self.assertTrue((self.model / manifest[key]).samefile(self.base / file))
        self.run.reset_mock()
        sm.setup()
        self.run.assert_called_once()
        self.answer.assert_called_once()

    def test_no_consent(self):
        for value in ("", "n", "ok"):
            self.answer.return_value = value
            sm.setup()
        self.answer.side_effect = EOFError
        sm.setup()
        self.tty.return_value = False
        sm.setup()
        self.assertEqual(self.answer.call_count, 4)
        self.assertEqual(self.run.call_count, 5)
        self.assertFalse(self.base.exists())
        self.assertNotIn("Open a new Terminal", self.display.getvalue())

    def test_space(self):
        self.disk.return_value.free -= 1
        sm.setup()
        self.answer.assert_not_called()
        self.run.assert_called_once()
        self.assertFalse(self.base.exists())

    def test_custom_path(self):
        os.environ["POCKETTITAN_MODEL"] = str(self.home)
        with self.assertRaises(OSError):
            sm.setup()
        (self.home / "config.json").touch()
        sm.setup()
        self.run.assert_called_once_with([str(sm.CLI), "doctor", "--model", str(self.home), "--disk-test"], check=True)
        self.answer.assert_not_called()

    def test_interruption_then_resume(self):
        def interrupt(cmd, check):
            if "per_layer_token_embd" in cmd:
                raise subprocess.CalledProcessError(1, cmd)
            self.fake(cmd, check)
        self.run.side_effect = interrupt
        with self.assertRaises(subprocess.CalledProcessError):
            sm.setup()
        self.assertFalse(self.model.exists())
        self.assertTrue((self.base / sm.WEIGHTS).exists())
        self.run.side_effect = self.fake
        sm.setup()
        self.assertTrue((self.model / "gsq.json").exists())
        self.assertEqual(self.answer.call_count, 2)

    def test_doctor_failure(self):
        self.run.side_effect = subprocess.CalledProcessError(1, ["doctor"])
        with self.assertRaises(subprocess.CalledProcessError):
            sm.setup()
        self.answer.assert_not_called()

    def test_existing_unmanaged_weights_are_preserved(self):
        target = self.base / sm.WEIGHTS
        target.parent.mkdir(parents=True)
        target.write_bytes(b"existing")
        with self.assertRaisesRegex(OSError, "without a download manifest"):
            sm.setup()
        self.assertEqual(target.read_bytes(), b"existing")
        self.answer.assert_not_called()

    def test_model_check_failure_never_advertises_ready(self):
        self.model.mkdir(parents=True)
        (self.model / "config.json").touch()
        self.run.side_effect = subprocess.CalledProcessError(1, ["doctor"])
        with self.assertRaises(subprocess.CalledProcessError):
            sm.setup()
        self.assertNotIn("Open a new Terminal", self.display.getvalue())
        self.answer.assert_not_called()

    def test_redirected_output(self):
        self.output_tty.return_value = False
        sm.setup()
        self.answer.assert_not_called()
        self.run.assert_called_once()

    def test_manifest_interruption(self):
        with patch.object(sm.json, "dump", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            sm.setup()
        self.assertFalse(self.model.exists())
        self.assertFalse((self.base / ("." + sm.MODEL + ".setup") / "gsq.json").exists())
        sm.setup()
        self.assertTrue((self.model / "gsq.json").is_file())

    def test_confirmed_assistant_download(self):
        self.tty.return_value = False
        self.output_tty.return_value = False
        sm.setup(approved=True)
        self.answer.assert_not_called()
        self.assertTrue((self.model / "gsq.json").is_file())

    def test_explicit_download_cannot_bypass_disk_check(self):
        self.disk.return_value.free = 20_000_000_000
        with self.assertRaisesRegex(OSError, "Insufficient disk space"):
            sm.setup(approved=True)
        self.assertFalse(self.base.exists())
        self.run.assert_called_once()
