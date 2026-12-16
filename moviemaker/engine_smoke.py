"""Checks installed Windows process/extraction components; does not run video AI."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

from .windows_child import independent_popen
from .windows_job import ProcessJob


def verify_frozen_prerequisites():
    import psutil
    import py7zr

    # Execute archive validation/extraction with the bundled libraries, not just
    # import them. Use only an isolated fixture, no cache writes or downloads.
    with tempfile.TemporaryDirectory(prefix="moviemaker-runtime-smoke-") as folder:
        root = Path(folder)
        sentinel = root / "check.txt"
        sentinel.write_bytes(b"MovieMaker 7z check")
        archive = root / "check.7z"
        with py7zr.SevenZipFile(archive, "w") as z:
            z.write(sentinel, "check.txt")
        dest = root / "unpacked"
        with py7zr.SevenZipFile(archive, "r", max_extract_size=4096) as z:
            entries = z.list()
            if len(entries) != 1 or not entries[0].is_file or entries[0].is_symlink:
                raise RuntimeError("Bundled archive could not verify its test fixture.")
            z.extractall(path=dest)
        if (dest / "check.txt").read_bytes() != sentinel.read_bytes():
            raise RuntimeError("Bundled archive component did not extract its test payload.")

        cmd = Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe"
        scoped = ProcessJob()
        child = None
        try:
            child = independent_popen([str(cmd), "/d", "/q", "/c", "set /p token= & exit /b 37"],
                                      cwd=root, shell=False, stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            scoped.assign(child)
            if psutil.Process(child.pid).ppid() != os.getpid():
                raise RuntimeError("Windows worker is not a child of MovieMaker.")
            try:
                child.communicate(b"go\r\n", timeout=6)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Windows process fixture did not complete.") from exc
            if child.returncode != 37:
                raise RuntimeError(f"Unexpected Windows child exit code: {child.returncode!r}")
        finally:
            scoped.close()
            if child is not None and child.poll() is None:
                child.kill()
                child.wait(timeout=5)
