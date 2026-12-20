import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.wan_animate2_dev import model_files as models


class AnimateModelTest(unittest.TestCase):
    def test_selected_template_manifest(self):
        self.assertEqual({f.path.split("/")[0] for f in models.FILES},
                         {"diffusion_models", "loras", "text_encoders", "clip_vision", "vae"})
        self.assertEqual(len(models.FILES), 5)
        self.assertEqual(models.TOTAL_BYTES, 25_645_113_843)

    def test_wrong_revision_does_not_create_directory_or_request(self):
        with TemporaryDirectory() as tmp, patch.object(models.store, "_request_stream") as request:
            with self.assertRaises(models.store.ModelStoreError):
                models.download(cache=tmp, confirmed_revision="main")
            request.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_download_offline_verification_and_same_size_corruption(self):
        sample = b"known small fixture"
        target = models.store.ModelFile("clip_vision/fixture.safetensors", len(sample),
                                        hashlib.sha256(sample).hexdigest())
        with TemporaryDirectory() as tmp, patch.object(models, "FILES", (target,)), \
             patch.object(models.store, "_request_stream", return_value=BytesIO(sample)) as request:
            self.assertEqual(models.verify(tmp)[0].status, "missing")
            self.assertEqual(list(Path(tmp).iterdir()), [])
            folder = models.download(cache=tmp, confirmed_revision=models.REVISION)
            request.assert_called_once_with(target, start=0, repository=models.REPOSITORY,
                                            revision=models.REVISION)
            self.assertEqual(folder, models.snapshot_root(tmp))
            self.assertEqual(models.verify(tmp)[0].status, "verified")
            models.download(cache=tmp, confirmed_revision=models.REVISION)
            actual = folder / target.path
            actual.write_bytes(b"x" * len(sample))
            self.assertEqual(models.verify(tmp)[0].status, "invalid")
            with self.assertRaises(models.store.ModelStoreError):
                models.download(cache=tmp, confirmed_revision=models.REVISION)
            self.assertEqual(actual.read_bytes(), b"x" * len(sample))
            self.assertEqual(request.call_count, 1)
