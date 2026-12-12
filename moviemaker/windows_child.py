"""Launch vendor tools without the frozen application's DLL search directory."""
from contextlib import contextmanager
import os
import subprocess
import sys
import threading


_DLL_LOCK = threading.Lock()


@contextmanager
def _independent_dlls(kernel, ctypes, bundled):
    # PyInstaller prepends sys._MEIPASS via SetDllDirectoryW and Windows
    # inherits it into subprocesses. An env PATH whitelist alone is insufficient.
    with _DLL_LOCK:
        size = kernel.GetDllDirectoryW(0, None)
        if not size:
            # The frozen app has no added DLL directory to clear.
            yield
            return
        previous = ctypes.create_unicode_buffer(size + 1)
        count = kernel.GetDllDirectoryW(len(previous), previous)
        if not 0 < count < len(previous):
            raise ctypes.WinError()
        if os.path.normcase(os.path.normpath(previous.value)) != os.path.normcase(os.path.normpath(bundled)):
            # Do not alter a DLL directory set by another owner.
            raise OSError("Cannot verify the frozen app DLL directory")
        if not kernel.SetDllDirectoryW(None):
            raise ctypes.WinError()
        try:
            yield
        finally:
            if not kernel.SetDllDirectoryW(previous.value):
                raise ctypes.WinError()


def independent_popen(*args, **kwargs):
    frozen_path = getattr(sys, "_MEIPASS", None)
    if os.name != "nt" or not frozen_path:
        return subprocess.Popen(*args, **kwargs)
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetDllDirectoryW.argtypes = (wintypes.DWORD, wintypes.LPWSTR)
    kernel.GetDllDirectoryW.restype = wintypes.DWORD
    kernel.SetDllDirectoryW.argtypes = (wintypes.LPCWSTR,)
    kernel.SetDllDirectoryW.restype = wintypes.BOOL
    with _independent_dlls(kernel, ctypes, frozen_path):
        return subprocess.Popen(*args, **kwargs)
