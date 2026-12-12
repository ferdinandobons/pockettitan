import os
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
