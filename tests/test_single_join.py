"""Verify the opt-in multipart read join without loading a model or reading the SSD."""
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from threading import Event
import unittest
from unittest.mock import patch

from pockettitan import gguf_experts


class CountedPart(Future):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.joining = Event()

    def exception(self, timeout=None):
        self.calls.append("exception")
        self.joining.set()
        return super().exception(timeout)

    def result(self, timeout=None):
        self.calls.append("result")
        return super().result(timeout)

    def cancelled(self):
        self.calls.append("cancelled")
        return super().cancelled()


@patch.object(gguf_experts, "SINGLE_JOIN", True)
class SingleJoin(unittest.TestCase):
    def test_success_checks_each_part_once(self):
        for method in ("result", "exception"):
            with self.subTest(method=method):
                parts = [CountedPart() for _ in range(3)]
                for part in parts:
                    part.set_result(None)
                self.assertIsNone(getattr(gguf_experts.MultiFuture(parts), method)())
                for part in parts:
                    self.assertEqual(part.calls, ["exception"])

    def test_first_error_in_part_order_wins(self):
        for method in ("result", "exception"):
            with self.subTest(method=method):
                parts = [CountedPart() for _ in range(3)]
                first = OSError("first part")
                parts[2].cancel()
                parts[1].set_exception(ValueError("second part"))
                parts[0].set_exception(first)
                joined = gguf_experts.MultiFuture(parts)
                if method == "result":
                    with self.assertRaises(OSError) as caught:
                        joined.result()
                    self.assertIs(caught.exception, first)
                else:
                    self.assertIs(joined.exception(), first)
                for part in parts:
                    self.assertEqual(part.calls, ["exception"])

    def test_cancellation_before_another_failure(self):
        parts = [Future() for _ in range(3)]
        parts[0].set_result(None)
        parts[1].cancel()
        parts[2].set_exception(OSError("later part"))
        joined = gguf_experts.MultiFuture(parts)
        self.assertIsInstance(joined.exception(), CancelledError)
        with self.assertRaises(CancelledError):
            joined.result()

    def test_failure_does_not_release_buffer_before_last_writer(self):
        for method in ("result", "exception"):
            for cancelled in (False, True):
                with self.subTest(method=method, cancelled=cancelled), ThreadPoolExecutor(1) as pool:
                    first, last = Future(), CountedPart()
                    if cancelled:
                        first.cancel()
                    else:
                        first.set_exception(OSError("first part"))
                    last.set_running_or_notify_cancel()
                    joined = gguf_experts.MultiFuture([first, last])
                    outcome = pool.submit(getattr(joined, method))
                    try:
                        self.assertTrue(last.joining.wait(timeout=2))
                        self.assertFalse(outcome.done())
                    finally:
                        last.set_result(None)
                    expected = CancelledError if cancelled else OSError
                    if method == "result":
                        with self.assertRaises(expected):
                            outcome.result(timeout=2)
                    else:
                        self.assertIsInstance(outcome.result(timeout=2), expected)


class OriginalJoin(unittest.TestCase):
    @patch.object(gguf_experts, "SINGLE_JOIN", False)
    def test_disabled_keeps_original_path(self):
        part = CountedPart()
        part.set_result(None)
        self.assertIsNone(gguf_experts.MultiFuture([part]).result())
        self.assertEqual(part.calls, ["exception", "result"])
