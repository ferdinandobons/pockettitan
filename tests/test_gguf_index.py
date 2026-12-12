from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import types
import sys
from pockettitan import gguf_index as index


class LoadScope(unittest.TestCase):
    def test_scope_and_validation(self):
        fake = types.SimpleNamespace()
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, {"gguf": fake}):
            f = Path(d) / "model.gguf"
            f.write_bytes(b"abc")
            with patch.object(fake, "GGUFReader", create=True) as reader:
                reader.return_value.tensors = [types.SimpleNamespace(name="demo", data_offset=2, n_bytes=1,
                                                                       shape=[1], tensor_type=3)]
                reader.return_value.fields = {}
                with index.loading():
                    first = index.read(f)
                    with index.loading():
                        self.assertIs(first, index.read(str(f)))
                    reader.assert_called_once()
                    self.assertFalse(hasattr(first.tensors[0], "data"))
                    f.write_bytes(b"abcd")
                    with self.assertRaises(OSError):
                        index.read(f)
                with index.loading():
                    self.assertEqual(first, index.read(f))
                self.assertEqual(reader.call_count, 2)


class SelectiveIndex(unittest.TestCase):
    def test_bounds(self):
        import struct
        field = struct.pack("<IQQ", 8, 1, 2) + b"ab"
        self.assertEqual(index._array_end(field, 0, True), len(field))
        for bad in (field[:8], field[:-1], struct.pack("<IQ", 5, 2**64 - 1),
                    struct.pack("<IQQ", 8, 2, 8) + b"12345678"):
            with self.assertRaises(ValueError):
                index._array_end(bad, 0, True)
        with self.assertRaises(ValueError):
            index._array_end(field[:14], 0, False)

    def test_actual_file(self):
        try:
            import gguf
            import numpy as np
        except ImportError:
            self.skipTest("requires gguf and numpy")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "fixture.gguf"
            writer = gguf.GGUFWriter(f, "test")
            writer.add_token_list(["", "città", "東京", "🤗"])
            writer.add_token_merges(["a b", "ab c"])
            writer.add_token_types([1, 2, 3, 4])
            writer.add_array("test.ple.head_offsets", [0, 7])
            writer.add_array("test.ple.head_vocab_sizes", [7, 3])
            writer.add_array("other.tokens", ["stay", "intact"])
            writer.add_tensor("demo", np.arange(32, dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            with patch("importlib.metadata.version", return_value="unknown"):
                self.assertIs(type(index._reader(gguf, f)), gguf.GGUFReader)
                control = index.read(f)
            with patch("importlib.metadata.version", side_effect=PackageNotFoundError):
                self.assertEqual(index.read(f), control)
            with patch.object(index, "_array_end", wraps=index._array_end) as scan:
                actual = index.read(f)
                calls = scan.call_count
                scan.reset_mock()  # release the mapped fixture before asserting on Windows
                if version("gguf") == "0.19.0":
                    self.assertEqual(calls, 3)
            self.assertEqual(actual, control)
            self.assertEqual(actual.heads, ([0, 7], [7, 3]))
            self.assertEqual(index._reader(gguf, f).fields["other.tokens"].contents(), ["stay", "intact"])

    def test_big_endian_uses_standard_fields(self):
        try:
            import gguf
            import numpy as np
        except ImportError:
            self.skipTest("requires gguf and numpy")
        if version("gguf") != "0.19.0":
            self.skipTest("only the audited version has the selective path")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "big.gguf"
            writer = gguf.GGUFWriter(f, "test", endianess=gguf.GGUFEndian.BIG)
            writer.add_token_list(["abc", "東京"])
            writer.add_token_types([1, 2])
            writer.add_tensor("demo", np.arange(32, dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            with patch("importlib.metadata.version", return_value="unknown"):
                expected = index.read(f)
            with patch.object(index, "_array_end", side_effect=AssertionError("unexpected fast path")):
                self.assertEqual(index.read(f), expected)
                tokens = index._reader(gguf, f).fields["tokenizer.ggml.tokens"].contents()
                self.assertEqual(tokens, ["abc", "東京"])
