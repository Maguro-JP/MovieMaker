from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock
from zipfile import ZipFile

from hunyuan15_cp314_profile import profile_root
from hunyuan15_cp314_stage import inspect_cached_wheels, inspect_imports, EXPECTED


class CP314Stage(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve() / "default"
        self.base.mkdir()
        self.exe = self.base / "python"
        self.exe.touch()
        self.root = profile_root(self.base)
        wheels = self.root / "wheels"
        wheels.mkdir(parents=True)
        self.wheel = "fixture-1.0-py3-none-any.whl"
        with ZipFile(wheels / self.wheel, "w") as z:
            z.writestr("fixture.py", "test = True")
        self.marker = self.base / "hunyuan15-active.json"
        self.marker.write_text("CP312 sentinel")
        self.experimental = self.root / "hunyuan15-active.json"
        self.experimental.write_text("Previously selected CP314 slot")
        self.manifest = {self.wheel: {"sha256": "a"*64}}
        self.verify = Mock()

    def run_fixture(self, inspection):
        with (patch("hunyuan15_cp314_stage.wheel_manifest", return_value=self.manifest),
              patch("hunyuan15_staged_runtime.run_external", return_value=SimpleNamespace(returncode=0)) as proc):
            result = inspect_cached_wheels(self.base, self.base, self.exe, verify=self.verify, inspect=inspection)
            self.assertEqual(proc.call_count, 3)
            args = proc.call_args_list[1].args[0]
            self.assertIn("--no-index", args)
            self.assertIn("--require-hashes", args)
        self.assertEqual(self.marker.read_text(), "CP312 sentinel")
        self.assertEqual(self.experimental.read_text(), "Previously selected CP314 slot")
        self.assertEqual(list((self.root/"slots").iterdir()), [])
        self.verify.assert_called_once_with(self.exe)
        return result

    def test_success_not_ready_does_not_publish_and_disposes(self):
        def inspect(exe, slot):
            self.assertEqual(slot.parent, self.root / "slots")
            self.assertEqual(exe.parent.parent, slot)
            self.assertIn("--hash=sha256:" + "a"*64, (slot / "app-wheel-lock.txt").read_text())
            return True
        self.assertEqual(self.run_fixture(inspect), {"ready": False, "imports_verified": True})

    def test_failure_preserves_and_disposes(self):
        self.assertEqual(self.run_fixture(lambda *_: False), {"ready": False, "imports_verified": False})

    def test_redirected_slots_stop_before_launch(self):
        try:
            (self.root / "slots").symlink_to(self.base, target_is_directory=True)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaisesRegex(ValueError, "redirected"):
            inspect_cached_wheels(self.base, self.base, self.exe, verify=self.verify)
        self.verify.assert_not_called()

    def test_positive_worker_output_requires_exit_zero_and_exact_final_line(self):
        for rc, stdout, expected in [(0, b"warning\n" + EXPECTED + b"\n", True),
                                     (1, EXPECTED, False), (0, EXPECTED + b"\nother", False),
                                     (0, b"", False)]:
            with self.subTest(rc=rc, stdout=stdout), patch("hunyuan15_cp314_stage.run_external",
                    return_value=SimpleNamespace(stdout=stdout, returncode=rc)) as run:
                self.assertIs(inspect_imports(self.exe, self.root), expected)
                args = run.call_args.args[0]
                self.assertEqual(args[1:3], ["-I","-B"])
                self.assertEqual(args[-2:], ["--slot", str(self.root)])

    def test_existing_gpu_path_still_publishes_only_after_probe(self):
        from hunyuan15_staged_runtime import install_verified
        with patch("hunyuan15_staged_runtime.run_external", return_value=SimpleNamespace(returncode=0)):
            r = install_verified(self.root, self.exe, self.root / "wheels",
                                 {self.wheel: "a"*64}, probe=lambda _: {"ready": True})
        self.assertEqual(r, {"ready": True})
        self.assertIn('"slot"', self.experimental.read_text())
        self.assertEqual(len(list((self.root / "slots").iterdir())), 1)
        self.assertEqual(self.marker.read_text(), "CP312 sentinel")

    def test_cpu_message_cannot_pass_gpu_gate(self):
        from hunyuan15_cp314_stage import probe_gpu, EXPECTED_GPU
        exe = self.root / "slots" / "x" / "Scripts" / "python.exe"
        for rc, stdout, allowed in [(0, EXPECTED, False), (2, EXPECTED_GPU, False),
                                    (0, EXPECTED_GPU, True)]:
            with patch("hunyuan15_cp314_stage.run_external", return_value=SimpleNamespace(returncode=rc, stdout=stdout)) as run:
                self.assertIs(probe_gpu(exe)["ready"], allowed)
                self.assertEqual(run.call_args.args[0][-3:], ["--slot", str(exe.parent.parent), "--gpu"])

    def test_promotion_changes_only_cp314_and_only_on_success(self):
        from hunyuan15_cp314_stage import install_gpu_cached_wheels
        with (patch("hunyuan15_cp314_stage.wheel_manifest", return_value=self.manifest),
              patch("hunyuan15_staged_runtime.run_external", return_value=SimpleNamespace(returncode=0))):
            args = (self.base, self.base, self.exe)
            denied = install_gpu_cached_wheels(*args, verify=self.verify, probe=lambda _: {"ready":False})
            self.assertIs(denied["ready"], False)
            self.assertEqual(self.experimental.read_text(), "Previously selected CP314 slot")
            self.assertEqual(list((self.root / "slots").iterdir()), [])
            ok = install_gpu_cached_wheels(*args, verify=self.verify, probe=lambda _: {"ready":True})
        self.assertIs(ok["ready"], True)
        self.assertIn('"slot"', self.experimental.read_text())
        self.assertEqual(self.marker.read_text(), "CP312 sentinel")
