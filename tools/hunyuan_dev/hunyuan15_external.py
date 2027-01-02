"""Launch external tools without inheriting the Windows frozen application DLL directory.

PyInstaller documents that SetDllDirectoryW propagates to child processes.
Only process creation is inside the lock; execution and validation are outside.
This lock coordinates Dev launch sites, not arbitrary Qt/plugin DLL loads.
"""
from contextlib import contextmanager
import ntpath
import os
import subprocess
import sys
from threading import Lock

_CREATE_LOCK = Lock()


def _windows_bundle():
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", None)
    return None


def _child_path(env, bundle):
    """Filter only entries at or under the bundle root, not similar prefixes."""
    filtered = dict(env)
    root = ntpath.normcase(ntpath.normpath(bundle))
    def within(path):
        part = ntpath.normcase(ntpath.normpath(path.strip().strip('"')))
        return part == root or part.startswith(root.rstrip("\\") + "\\")
    for key, value in env.items():
        if key.upper() == "PATH":
            filtered[key] = ";".join(p for p in value.split(";") if not within(p))
    return filtered


@contextmanager
def _standard_windows_dll_search():
    import ctypes
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    get = api.GetDllDirectoryW
    get.argtypes = (wintypes.DWORD, wintypes.LPWSTR)
    get.restype = wintypes.DWORD
    set_ = api.SetDllDirectoryW
    set_.argtypes = (wintypes.LPCWSTR,)
    set_.restype = wintypes.BOOL

    # Windows supports up to 32,767 UTF-16 code units in an extended path.
    buf = ctypes.create_unicode_buffer(32768)
    ctypes.set_last_error(0)
    length = get(len(buf), buf)
    err = ctypes.get_last_error()
    if length >= len(buf) or (not length and err):
        raise ctypes.WinError(err or 122)
    previous = buf.value if length else None
    if not set_(None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        if not set_(previous):
            raise ctypes.WinError(ctypes.get_last_error())


def run_external(args, *, input=None, capture_output=False, timeout=None, env=None, **kwargs):
    bundle = _windows_bundle()
    if not bundle:
        return subprocess.run(args, input=input, capture_output=capture_output, timeout=timeout,
                              env=env, **kwargs)
    if input is not None:
        if kwargs.get("stdin") is not None:
            raise ValueError("stdin and input are mutually exclusive")
        kwargs["stdin"] = subprocess.PIPE
    if capture_output:
        if kwargs.get("stdout") is not None or kwargs.get("stderr") is not None:
            raise ValueError("capture_output and explicit stdout/stderr are mutually exclusive")
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    drive, tail = ntpath.splitdrive(os.fspath(args[0])) if isinstance(args, (list, tuple)) and args else ("", "")
    if not drive or not ntpath.isabs(tail) or kwargs.get("shell") or kwargs.get("executable"):
        raise ValueError("Dev launches require an absolute executable and no shell")
    child_env = _child_path(os.environ if env is None else env, bundle)
    proc = None
    try:
        with _CREATE_LOCK, _standard_windows_dll_search():
            proc = subprocess.Popen(args, env=child_env, **kwargs)
    except OSError:
        # If restoring the parent failed after CreateProcess, don't leak a child.
        if proc is not None:
            with proc:
                proc.kill()
                proc.communicate()
        raise
    with proc:
        try:
            stdout, stderr = proc.communicate(input, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            proc.kill()
            e.stdout, e.stderr = proc.communicate()
            raise
        except BaseException:
            proc.kill()
            raise
        return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
