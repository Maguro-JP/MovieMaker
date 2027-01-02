"""Launcher contract, testing fake Windows boundary and real host subprocess."""
from contextlib import contextmanager
from unittest.mock import Mock, patch
import subprocess
import sys
import unittest

import hunyuan15_external as ext


class ExternalTest(unittest.TestCase):
    ROOT = r"C:\\App\\_internal"
    EXE = r"C:\\Python312\\python.exe"

    def test_only_bundle_tree_removed_case_insensitively(self):
        env = {"Path": r'"C:\\App\\_internal";c:\\app\\_internal\\plugins;C:\\APP\\_internal2;C:\\Other', "KEEP": "1"}
        clean = ext._child_path(env, self.ROOT)
        self.assertEqual(clean, {"Path":r"C:\\APP\\_internal2;C:\\Other","KEEP":"1"})
        self.assertIn("plugins",env["Path"])

    def contract(self, behavior=None, exit_error=None):
        marks=[]
        @contextmanager
        def dll():
            marks.append("clear")
            try:
                yield
            finally:
                marks.append("restore")
                if exit_error:
                    raise exit_error
        proc=Mock(args=[self.EXE],returncode=0)
        proc.__enter__=Mock(return_value=proc)
        proc.__exit__=Mock(return_value=False)
        def communicate(payload=None,timeout=None):
            marks.append(("wait",payload,timeout))
            if behavior == "timeout" and timeout is not None:
                raise subprocess.TimeoutExpired(proc.args,timeout)
            return b"ok",b""
        proc.communicate.side_effect=communicate
        proc.kill.side_effect=lambda:marks.append("kill")
        def launch(args,**kw):
            marks.append("create")
            self.assertEqual(kw["env"],{"PATH":r"C:\\Other"})
            if behavior == "create":
                raise FileNotFoundError()
            self.assertEqual(kw["stdin"],subprocess.PIPE)
            self.assertEqual(kw["stdout"],subprocess.PIPE)
            self.assertEqual(kw["stderr"],subprocess.PIPE)
            return proc
        for f in (patch.object(ext, "_windows_bundle",return_value=self.ROOT),
                  patch.object(ext,"_standard_windows_dll_search",dll),
                  patch.object(ext.subprocess,"Popen",launch)):
            f.start()
            self.addCleanup(f.stop)
        return marks

    def call(self):
        return ext.run_external([self.EXE],input=b"in",capture_output=True,timeout=5,
                                env={"PATH":self.ROOT+r";C:\\Other"})

    def test_restore_before_wait(self):
        marks=self.contract()
        self.assertEqual(self.call().stdout,b"ok")
        self.assertEqual(marks,["clear","create","restore",("wait",b"in",5)])

    def test_creation_failure_restores(self):
        marks=self.contract("create")
        with self.assertRaises(FileNotFoundError):
            self.call()
        self.assertEqual(marks,["clear","create","restore"])

    def test_timeout_kills_outside_window_with_captured_output(self):
        marks=self.contract("timeout")
        with self.assertRaises(subprocess.TimeoutExpired) as raised:
            self.call()
        self.assertEqual(raised.exception.stdout,b"ok")
        self.assertEqual(marks,["clear","create","restore",("wait",b"in",5),"kill",("wait",None,None)])

    def test_restore_failure_does_not_leak_process(self):
        marks=self.contract(exit_error=OSError("blocked"))
        with self.assertRaisesRegex(OSError,"blocked"):
            self.call()
        self.assertEqual(marks,["clear","create","restore","kill",("wait",None,None)])

    def test_relative_windows_launch_is_rejected_before_spawn(self):
        with patch.object(ext,"_windows_bundle",return_value=self.ROOT), patch.object(ext.subprocess,"Popen") as p:
            for path in ("python.exe", r"\Python312\python.exe", r"C:python.exe", "C:"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    ext.run_external([path])
            p.assert_not_called()

    def test_unfrozen_host_executes_real_child(self):
        with patch.object(ext,"_windows_bundle",return_value=None):
            p=ext.run_external([sys.executable,"-I","-B","-c","import sys; print(sys.stdin.read())"],
                 input="local",text=True,capture_output=True,timeout=5)
        self.assertEqual((p.returncode,p.stdout,p.stderr),(0,"local\n",""))
