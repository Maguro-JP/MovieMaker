import contextlib
from pathlib import PureWindowsPath
import unittest
from hunyuan15_windows_paths import choose_python, default_windows_root, pythoncore_paths


class Registry:
    HKEY_CURRENT_USER = 1
    HKEY_LOCAL_MACHINE = 2
    KEY_READ = 4
    KEY_WOW64_64KEY = 8
    REG_SZ = 1

    def __init__(self, entries):
        self.entries = entries
        self.opened = []

    @contextlib.contextmanager
    def OpenKey(self, hive, name, reserved, access):
        self.opened.append((hive,name,access))
        if hive not in self.entries:
            raise FileNotFoundError()
        yield self.entries[hive]

    @staticmethod
    def QueryValueEx(key, name):
        if name not in key:
            raise FileNotFoundError()
        return key[name], 1


class WindowsPathsTests(unittest.TestCase):
    def test_uses_only_per_user_and_machine_exact_registration(self):
        reg=Registry({1:{"ExecutablePath":r"C:\User\Python312\python.exe"},2:{"":r"C:\Program Files\Python312"}})
        paths=list(pythoncore_paths(reg))
        self.assertEqual(paths,[PureWindowsPath(r"C:\User\Python312\python.exe"),PureWindowsPath(r"C:\Program Files\Python312\python.exe")])
        self.assertEqual(reg.opened,[(i,r"Software\Python\PythonCore\3.12\InstallPath",12) for i in (1,2)])

    def test_bad_registry_values_never_become_fallback_commands(self):
        for bad in [r"relative\python.exe",r"\\server\share\python.exe",r"C:\Python\..\python.exe",r"C:\Python\runner.exe"]:
            reg=Registry({1:{"ExecutablePath":bad,"":r"C:\Python"},2:{"":r"D:\Python"}})
            self.assertEqual(list(pythoncore_paths(reg)),[PureWindowsPath(r"D:\Python\python.exe")])
        self.assertEqual(list(pythoncore_paths(Registry({1:{"":r"C:\Python","ExecutableArguments":"bad"}}))),[])

    def test_override_is_exclusive_and_invalid_discovery_can_fall_through(self):
        a=PureWindowsPath(r"C:\First\python.exe")
        b=PureWindowsPath(r"C:\Second\python.exe")
        self.assertEqual(choose_python(None,[a,b],lambda p:p==b,to_path=PureWindowsPath),b)
        self.assertIsNone(choose_python(a,[b],lambda p:p==b,to_path=PureWindowsPath))

    def test_root_is_independent_and_rejects_relative_or_network_path(self):
        self.assertEqual(default_windows_root({"LOCALAPPDATA":r"C:\Users\User Name\AppData\Local"}),
                         PureWindowsPath(r"C:\Users\User Name\AppData\Local\MovieMaker-Hunyuan-Dev"))
        for bad in [r"relative\AppData",r"\\server\share\Local",r"C:Local"]:
            self.assertIsNone(default_windows_root({"LOCALAPPDATA":bad}))
