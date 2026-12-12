"""User-scoped CLI registration. Test only temporary shell profiles."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts.install_command import BIN, LINE, install


@unittest.skipUnless(os.name == "posix", "Mac shell setup")
class CommandTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="fake home ")))
        self.cli = self.home / "project directory/.venv/bin/pockettitan"
        self.cli.parent.mkdir(parents=True)
        self.cli.write_text('#!/bin/sh\necho "tested $1"\n')
        self.cli.chmod(0o755)
        self.bin = self.home / BIN

    def test_shell_resolution(self):
        for shell, name in (("zsh", ".zshrc"), ("bash", ".bash_profile")):
            if not shutil.which(shell):
                continue
            with self.subTest(shell=shell):
                rc = self.home / name
                rc.write_text('export ORIGINAL=kept')
                for _ in range(2):
                    install(self.cli, self.home, shell)
                self.assertEqual(rc.read_text().count(LINE), 1)
                result = subprocess.check_output([shell, "-f" if shell=="zsh" else "--norc",
                    "-c", 'source "$1" && test "$ORIGINAL" = kept && pockettitan --version',
                    shell, str(rc)], env={"HOME":str(self.home), "PATH":"/usr/bin:/bin"}, cwd="/", text=True)
                self.assertEqual(result.strip(), "tested --version")

    def test_preserve_other_command(self):
        self.bin.mkdir(parents=True)
        target = self.bin / "pockettitan"
        target.write_text("custom")
        with self.assertRaises(OSError):
            install(self.cli, self.home, "zsh")
        self.assertEqual(target.read_text(), "custom")
        self.assertFalse((self.home / ".zshrc").exists())

    def test_no_unrelated_commands_in_path(self):
        self.bin.mkdir(parents=True)
        (self.bin / "python").touch()
        with self.assertRaises(OSError):
            install(self.cli, self.home, "zsh")
        self.assertFalse((self.home / ".zshrc").exists())

    def test_existing_executable_is_reported_and_preserved(self):
        import contextlib
        import io
        from unittest.mock import patch
        old = self.home / "pockettitan"
        old.write_text("custom")
        old.chmod(0o755)
        with patch.dict(os.environ, PATH=str(self.home)), contextlib.redirect_stdout(io.StringIO()) as out:
            install(self.cli, self.home, "zsh")
        self.assertIn(str(old), out.getvalue())
        self.assertEqual(old.read_text(), "custom")
