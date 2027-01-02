import json
import os
import subprocess
import sys
import types
import unittest

import hunyuan15_cp314_abi as probe


class Abi(unittest.TestCase):
    def fake(self, **changes):
        def run(cmd, **opts):
            self.assertEqual(cmd[:6], [sys.executable,"-I","-S","-B","-c",probe._CHILD])
            self.assertEqual(opts["timeout"], 12)
            self.assertNotIn("PYTHONPATH",opts["env"])
            data = dict(probe._EXPECTED, **changes)
            return types.SimpleNamespace(returncode=0, stdout=json.dumps(data).encode())
        return run

    def test_accept(self):
        probe.verify_python_abi(sys.executable, launch=self.fake())

    def test_bad_abi_and_arm(self):
        for change in ({"version":[3,12]}, {"pointer_bits":32},
                       {"free_threaded":True}, {"build_platform":"win-arm64"},
                       {"version":[3,14.0]}):
            with self.subTest(change=change), self.assertRaisesRegex(probe.AbiError,"CPython 3.14"):
                probe.verify_python_abi(sys.executable, launch=self.fake(**change))

    def test_timeout(self):
        def slow(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0],12)
        with self.assertRaisesRegex(probe.AbiError,"timed out"):
            probe.verify_python_abi(sys.executable, launch=slow)

    def test_malformed(self):
        for data in (b'bad',b'{"version":[3,14]} trailing',b'x'*4097,b'\xff'):
            with self.subTest(data=data[:10]), self.assertRaisesRegex(probe.AbiError,"No valid"):
                probe.verify_python_abi(sys.executable, launch=lambda *a, **k:
                                        types.SimpleNamespace(returncode=0, stdout=data))

    def test_cli(self):
        from contextlib import redirect_stdout, redirect_stderr
        import io
        from unittest.mock import patch
        stdout, stderr = io.StringIO(),io.StringIO()
        with patch.object(probe,"verify_python_abi"), redirect_stdout(stdout):
            self.assertEqual(probe.main(["--python",sys.executable]),0)
        self.assertEqual(stdout.getvalue().strip(),"Python ABI verified. Dependencies and GPU not checked.")
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as cm:
            probe.main(["--python","python"])
        self.assertEqual(cm.exception.code,2)
        self.assertIn("absolute",stderr.getvalue())

    def test_relative_path(self):
        with self.assertRaisesRegex(probe.AbiError,"absolute"):
            probe.verify_python_abi("python", launch=self.fake())

    @unittest.skipIf(sys.platform=="win32","non-Windows control only")
    def test_real_non_windows_rejects(self):
        with self.assertRaisesRegex(probe.AbiError,"Expected standard Windows"):
            probe.verify_python_abi(sys.executable)
