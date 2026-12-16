"""Test frozen-app DLL context contract, without pretending to start Windows on Linux."""
import ctypes
import unittest

from moviemaker.windows_child import _independent_dlls


class FakeKernel:
    def __init__(self, path):
        self.path = path
        self.changes = []

    def GetDllDirectoryW(self, size, buffer):
        if size:
            buffer.value = self.path
            return len(self.path)
        return len(self.path) + 1 if self.path else 0

    def SetDllDirectoryW(self, path):
        self.path = path
        self.changes.append(path)
        return True


class WindowsChildTest(unittest.TestCase):
    def test_removed_only_while_starting_child_and_restored_on_failure(self):
        frozen = r"C:\Program Files\MovieMaker\_internal"
        kernel = FakeKernel(frozen)
        with self.assertRaisesRegex(RuntimeError, "spawn failed"):
            with _independent_dlls(kernel, ctypes, frozen):
                self.assertIsNone(kernel.path)
                raise RuntimeError("spawn failed")
        self.assertEqual(kernel.changes, [None, frozen])

    def test_unrecognized_path_is_not_changed(self):
        kernel = FakeKernel(r"E:\Other")
        with self.assertRaisesRegex(OSError, "verify"):
            with _independent_dlls(kernel, ctypes, r"C:\MovieMaker"):
                self.fail("unexpected spawn")
        self.assertEqual(kernel.changes, [])
