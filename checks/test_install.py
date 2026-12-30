import tempfile
import unittest
from pathlib import Path
from tools.install_background import install


class LocalModelTests(unittest.TestCase):
    def test_reject_unexpected_file(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "source"
            dest = Path(folder) / "weights"
            src.write_bytes(b"incorrect")
            with self.assertRaises(ValueError):
                install(src, dest)
            self.assertFalse(dest.exists())
