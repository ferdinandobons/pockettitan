"""Local file tool tests using an isolated workspace and no model."""

import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pockettitan.local_files import READ_LIMIT, WRITE_LIMIT, Workspace


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors")
class LocalFiles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name)
        self.root = self.parent / "workspace"
        self.root.mkdir()
        self.ws = Workspace(self.root)

    def test_round_trip_nested_utf8_preserves_line_endings_and_private_mode(self):
        (self.root / "notes").mkdir()
        text = "Forecast\t🌤️\r\n東京\n"
        path = "notes/report 1.MD"
        message = self.ws.create_file(path, text)
        self.assertIn(path, message)
        self.assertIn(str(len(text.encode("utf-8"))), message)
        self.assertEqual(self.ws.read_file(path), text)
        self.assertEqual(stat.S_IMODE((self.root / path).stat().st_mode) & 0o177, 0)

    def test_only_text_extensions_created(self):
        for suffix in (".txt", ".md", ".csv", ".json", ".log", ".tsv"):
            self.ws.create_file("new" + suffix, "")
            self.assertEqual(self.ws.read_file("new" + suffix), "")
        for name in ("script", "run.sh", "run.command", "file.txt.py", "file.txt ", "data.bin"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.ws.create_file(name, "example")
            self.assertFalse((self.root / name).exists())
        (self.root / "source.py").write_text("x = 1", encoding="utf-8")
        self.assertEqual(self.ws.read_file("source.py"), "x = 1")

    def test_create_never_overwrites_or_creates_folders(self):
        self.ws.create_file("original.txt", "keep")
        with self.assertRaises(FileExistsError):
            self.ws.create_file("original.txt", "replace")
        self.assertEqual(self.ws.read_file("original.txt"), "keep")
        with self.assertRaises(FileNotFoundError):
            self.ws.create_file("unknown/new.txt", "data")
        self.assertFalse((self.root / "unknown").exists())

    def test_limits_count_utf8_bytes_and_reject_truncation(self):
        self.ws.create_file("exact.txt", "é" * (READ_LIMIT // 2))
        self.assertEqual(self.ws.read_file("exact.txt"), "é" * (READ_LIMIT // 2))
        self.ws.create_file("large.txt", "é" * (WRITE_LIMIT // 2))
        self.assertEqual((self.root / "large.txt").stat().st_size, WRITE_LIMIT)
        with self.assertRaises(ValueError):
            self.ws.read_file("large.txt")
        for text in ("é" * (WRITE_LIMIT // 2) + "x", "x" * (WRITE_LIMIT + 1)):
            with self.assertRaises(ValueError):
                self.ws.create_file("oversize.txt", text)
        self.assertFalse((self.root / "oversize.txt").exists())

    def test_invalid_text_and_scripts(self):
        for text in (b"bytes", "a\0b", "\x1b[31m", "\ud800", "#!/bin/sh\n", "\ufeff#!/bin/sh\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.ws.create_file("invalid.txt", text)
        self.assertFalse((self.root / "invalid.txt").exists())
        for raw in (b"\xff", b"before\0after", b"\x1b[0m"):
            (self.root / "raw").write_bytes(raw)
            with self.assertRaises(ValueError):
                self.ws.read_file("raw")

    def test_reject_unsafe_names_before_access(self):
        for path in ("", ".", "..", ".env", ".config/x.txt", "a/.b.txt", "a/../x.txt", "./x.txt",
                     "/absolute.txt", "a//b.txt", "a/./b.txt", "a/", "a\x00b", "a\nb.txt",
                     "a\u202eb.txt", "C:\\outside.txt", "..\\x.txt", "folder:name.txt"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    self.ws.read_file(path)
                with self.assertRaises(ValueError):
                    self.ws.create_file(path, "data")

    def test_symlinks_and_hard_links(self):
        other = self.parent / "outside.txt"
        other.write_text("outside", encoding="utf-8")
        (self.root / "linked").symlink_to(self.parent, target_is_directory=True)
        (self.root / "link.txt").symlink_to(other)
        (self.root / "dangling.txt").symlink_to(self.parent / "missing.txt")
        os.link(other, self.root / "hard.txt")
        for path in ("linked/outside.txt", "link.txt", "hard.txt", "dangling.txt"):
            with self.subTest(path=path):
                with self.assertRaises((ValueError, OSError)):
                    self.ws.read_file(path)
                with self.assertRaises((ValueError, OSError)):
                    self.ws.create_file(path, "replace")
        with self.assertRaises(OSError):
            self.ws.create_file("linked/new.txt", "data")
        self.assertFalse((self.parent / "new.txt").exists())
        self.assertFalse((self.parent / "missing.txt").exists())
        self.assertEqual(other.read_text(encoding="utf-8"), "outside")

    def test_refuse_directories_and_pipes(self):
        (self.root / "folder.txt").mkdir()
        os.mkfifo(self.root / "fifo.txt")
        for name in ("folder.txt", "fifo.txt"):
            with self.assertRaises(ValueError):
                self.ws.read_file(name)
            with self.assertRaises(OSError):
                self.ws.create_file(name, "data")

    def test_replaced_workspace_and_symlink_root(self):
        alias = self.parent / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            Workspace(alias)
        self.root.rename(self.parent / "original")
        self.root.mkdir()
        with self.assertRaises(ValueError):
            self.ws.create_file("new.txt", "data")
        self.assertFalse((self.root / "new.txt").exists())

    def test_swap_between_stat_and_open(self):
        actual_open = os.open
        path = self.root / "file.txt"
        path.write_text("original", encoding="utf-8")

        def replace_before_open(name, *args, **kwargs):
            if name == path.name:
                path.rename(self.root / "moved.txt")
                path.write_text("replacement", encoding="utf-8")
            return actual_open(name, *args, **kwargs)

        with patch("pockettitan.local_files.os.open", side_effect=replace_before_open):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.ws.read_file("file.txt")
