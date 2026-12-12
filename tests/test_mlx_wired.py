"""Exercise the process-wide MLX limit lifecycle without a GPU."""
import unittest
from unittest.mock import patch

from pockettitan.mlx_wired import WiredLimits


class FakeMLX:
    def __init__(self):
        self.limit = 0
        self.events = []

    def synchronize(self):
        self.events.append("sync")

    def device_info(self):
        return dict(memory_size=8_000_000_000, max_recommended_working_set_size=5_000_000_000)

    def set_wired_limit(self, size):
        self.events.append(size)
        old, self.limit = self.limit, size
        return old


@patch("platform.mac_ver", return_value=("15.0", (), "arm64"))
class WiredTests(unittest.TestCase):
    def setUp(self):
        self.limits, self.mx = WiredLimits(), FakeMLX()

    def acquire(self, extra="0.3"):
        return self.limits.acquire(self.mx, 1.881, 1_500_000_000, extra)

    def test_share_and_release_out_of_order(self, version):
        target, first = self.acquire()
        _, second = self.acquire()
        self.assertEqual(target, 3.681)
        first()
        first()
        self.assertEqual(self.mx.events, ["sync", 3_681_000_000])
        second()
        second()
        self.assertEqual(self.mx.events, ["sync", 3_681_000_000, "sync", 0])

    def test_conflict_retains_original(self, version):
        self.mx.limit = 123
        _, release = self.acquire()
        with self.assertRaises(RuntimeError):
            self.acquire("0.4")
        release()
        self.assertEqual(self.mx.limit, 123)

    def test_invalid_budget(self, version):
        for extra in ("nan", "inf", "-0.1", "2"):
            with self.assertRaises(ValueError):
                self.acquire(extra)
        version.return_value = ("14.5", (), "arm64")
        with self.assertRaises(RuntimeError):
            self.acquire()
        self.assertEqual(self.mx.events, [])

    def test_retry_failed_restore(self, version):
        _, release = self.acquire()
        with patch.object(self.mx, "set_wired_limit", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                release()
        release()
        self.assertEqual(self.mx.limit, 0)

    def test_normal_engine_and_opt_in_cannot_overlap(self, version):
        for first, second in ((None, "0.3"), ("0.3", None)):
            _, release = self.acquire(first)
            with self.assertRaises(RuntimeError):
                self.acquire(second)
            release()
        self.assertEqual(self.mx.events, ["sync", 3_681_000_000, "sync", 0])

    def test_recover_after_owner_lost(self, version):
        _, release = self.acquire()
        with patch.object(self.mx, "synchronize", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                release()
        target, close = self.acquire(None)
        self.assertIsNone(target)
        self.assertEqual(self.mx.limit, 0)
        close()


class LoadFailureTests(unittest.TestCase):
    def test_reset_failure_closes_engine_without_profile_write(self):
        import sys
        from unittest.mock import Mock
        from pockettitan import generate

        backend = Mock()
        engine = backend.MacEngine.return_value
        engine.new_cache.side_effect = MemoryError
        with patch.dict(sys.modules, {"pockettitan.fast_mlx": backend}), self.assertRaises(MemoryError):
            generate.MLXEngine("unused", 1.5)
        engine.close.assert_called_once_with(save_profile=False)

    def test_session_failure_closes_engine_without_profile_write(self):
        from pathlib import Path
        from pockettitan import generate

        with (patch("pockettitan.tokenizer.load_tokenizer") as load_tok,
              patch("pockettitan.core.warmstart.profile_path", return_value=None),
              patch.object(generate, "MLXEngine") as wrapper,
              patch.object(generate, "_make_session", side_effect=ValueError),
              self.assertRaises(ValueError)):
            generate.load({"path": Path("unused")}, {"engine": "mlx", "max_ctx": 4096})
        load_tok.assert_called_once_with(Path("unused"))
        self.assertIs(wrapper.call_args.kwargs["tokenizer"], load_tok.return_value)
        wrapper.return_value.e.close.assert_called_once_with(save_profile=False)
