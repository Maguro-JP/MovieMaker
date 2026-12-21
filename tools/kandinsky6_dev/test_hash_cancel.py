import hashlib
from pathlib import Path
import tempfile
from unittest import TestCase

from tools.kandinsky6_dev.model_store import verify
from tools.kandinsky6_dev.render_request import RenderCancelled


class HashCancelTest(TestCase):
    def test_real_file_hash_checks_cancel_before_next_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp, "weights.safetensors")
            before = b"\xab" * (3 * 1024 * 1024 + 17)
            file.write_bytes(before)
            entry = {"path": file.name, "bytes": len(before), "algorithm": "sha256",
                     "digest": hashlib.sha256(before).hexdigest()}
            manifest = {"files": [entry]}
            checks = 0

            def stop_after_first_chunk():
                nonlocal checks
                checks += 1
                if checks == 3:
                    raise RenderCancelled("cancelled during hash")

            with self.assertRaises(RenderCancelled):
                verify(tmp, manifest, check_cancel=stop_after_first_chunk)
            self.assertEqual(checks, 3)
            self.assertEqual(file.read_bytes(), before)
            self.assertEqual(verify(tmp, manifest), {file.name: "ready"})
