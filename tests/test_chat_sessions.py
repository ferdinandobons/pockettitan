"""Use independent macOS processes, no model or network."""
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from pockettitan import chat_sessions as cs


@unittest.skipUnless(sys.platform == "darwin", "Darwin record locks")
class ChatSessions(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = patch.dict(os.environ, POCKETTITAN_HOME=folder.name)
        env.start()
        self.addCleanup(env.stop)

    def start_chat(self):
        child = subprocess.Popen([sys.executable, "-c", """
from pockettitan.chat_sessions import admission
import time
with admission() as allowed:
    print(allowed, flush=True)
    time.sleep(20)
"""], stdout=subprocess.PIPE, text=True)
        self.addCleanup(child.stdout.close)
        self.addCleanup(child.wait, timeout=5)
        self.addCleanup(child.terminate)
        self.assertEqual(child.stdout.readline().strip(), "True")
        return child

    def test_keep_cancel_and_crash(self):
        old = self.start_chat()
        for decision, expected in [("", False), ("close 1", False), ("keep", True)]:
            with patch.object(cs, "decide", return_value=decision) as ask, cs.admission() as allowed:
                self.assertEqual(allowed, expected)
                ask.assert_called_once_with(old.pid)
                self.assertIsNone(old.poll())
        old.terminate()
        old.wait(timeout=5)
        with patch.object(cs, "decide") as ask, cs.admission() as allowed:
            self.assertTrue(allowed)
            ask.assert_not_called()

    def test_close_only_confirmed_process(self):
        old = self.start_chat()
        with patch.object(cs, "decide", return_value=f"close {old.pid}"), cs.admission() as allowed:
            self.assertTrue(allowed)
            self.assertIsNotNone(old.wait(timeout=5))

    def test_ended_during_prompt(self):
        old = self.start_chat()
        def choose(pid):
            old.terminate()
            old.wait(timeout=5)
            return f"close {pid}"
        with patch.object(cs, "decide", choose), patch.object(cs.os, "kill", wraps=os.kill) as kill:
            with cs.admission() as allowed:
                self.assertTrue(allowed)
            self.assertEqual(kill.call_count, 1)

    def test_terminal_disconnect_while_busy(self):
        import pty
        import signal
        master, slave = pty.openpty()
        try:
            child = subprocess.Popen([sys.executable, "-c", """
import signal, time
from pockettitan.chat_sessions import terminal_lifetime, admission
signal.signal(signal.SIGHUP, signal.SIG_IGN)
with terminal_lifetime(True), admission() as allowed:
    print(allowed, flush=True)
    time.sleep(20)
"""], stdin=slave, stdout=subprocess.PIPE, start_new_session=True, text=True)
            self.addCleanup(child.stdout.close)
            self.addCleanup(child.wait, timeout=5)
            self.addCleanup(child.terminate)
            self.assertEqual(child.stdout.readline().strip(), "True")
            os.write(master, b"still typing\n")
            with self.assertRaises(subprocess.TimeoutExpired):
                child.wait(timeout=0.15)
        finally:
            os.close(slave)
            os.close(master)
        self.assertEqual(child.wait(timeout=3), -signal.SIGTERM)
        with cs.admission() as allowed:
            self.assertTrue(allowed)
