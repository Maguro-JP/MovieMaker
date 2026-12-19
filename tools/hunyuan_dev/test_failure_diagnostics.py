"""Dev worker error codes survive the subprocess boundary without private text."""
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import hunyuan15_worker_dev as worker
import hunyuan15_native_dev as native
import hunyuan15_managed_render as managed

SECRET = "NOT-TO-BE-EXPOSED"
REQ = {"mode": "text", "cache": str(Path.cwd()), "prompt": SECRET}


class CudaOOM(RuntimeError):
    pass


def torch_stub(ready=True):
    return SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: ready,
        is_bf16_supported=lambda **_: ready,
        OutOfMemoryError=CudaOOM),
        version=SimpleNamespace(cuda="12.8"), bfloat16=object())


class DiagnosticsTest(unittest.TestCase):
    def worker_call(self, *, render, encode=None):
        out = io.StringIO()
        with (patch.object(worker, "read_request", return_value=REQ),
              patch.object(native, "render_request", side_effect=render),
              patch.object(worker, "encode", side_effect=encode),
              patch.object(sys, "path", sys.path.copy()),
              redirect_stderr(out), redirect_stdout(out)):
            rc = worker.main()
        self.assertEqual(out.getvalue(), "")
        return rc

    def test_native_codes_via_worker_entry(self):
        real = native.render_request
        def bad_verify(*_):
            raise ValueError(SECRET)
        def oom(*_):
            raise CudaOOM(SECRET)
        cases = [(10, lambda req: real(req, _torch=torch_stub(False))),
                 (12, lambda req: real(req, _torch=torch_stub(), _verify=bad_verify)),
                 (11, lambda req: real(req, _torch=torch_stub(), _verify=oom))]
        for expected, render in cases:
            with self.subTest(code=expected):
                self.assertEqual(self.worker_call(render=render), expected)

    def test_other_worker_stages(self):
        self.assertEqual(self.worker_call(render=lambda _: [], encode=OSError(SECRET)), 13)
        self.assertEqual(self.worker_call(render=lambda _: [], encode=ValueError(SECRET)), 14)
        self.assertEqual(self.worker_call(render=RuntimeError(SECRET)), 1)
        self.assertEqual(self.worker_call(render=lambda _: []), 0)

    def test_bridge_keeps_worker_output_private(self):
        for rc in (1, 10, 11, 12, 13, 14, 99):
            with self.subTest(code=rc):
                result = subprocess.CompletedProcess([], rc, SECRET, SECRET)
                with (patch.object(managed, "selected_python", return_value=Path(sys.executable)),
                      patch.object(managed.tempfile, "TemporaryDirectory") as temp,
                      patch.object(managed, "run_external", return_value=result) as run,
                      patch.object(managed.Path, "is_file", return_value=True)):
                    temp.return_value.__enter__.return_value = str(Path.cwd())
                    path = Path.cwd() / "dev-test-unused.mp4"
                    with self.assertRaises(managed.RenderError) as fail:
                        managed.render(Path.cwd(), REQ, path, Path(sys.executable),
                                       expected_frames=2, _check=lambda _: {"ready": True},
                                       _worker=Path(sys.executable))
                    self.assertNotIn(SECRET, str(fail.exception))
                    self.assertEqual(run.call_count, 1)
                    self.assertEqual(run.call_args.kwargs["stdout"], subprocess.DEVNULL)
                    self.assertEqual(run.call_args.kwargs["stderr"], subprocess.DEVNULL)
                    if rc in managed.WORKER_FAILURES:
                        self.assertEqual(str(fail.exception), managed.WORKER_FAILURES[rc])
