"""Temporary offline CP314 dependency install. Never marks a runtime active."""
from pathlib import Path
import subprocess

from hunyuan15_cp314_abi import verify_python_abi
from hunyuan15_cp314_profile import profile_root, wheel_manifest
from hunyuan15_external import run_external
from hunyuan15_runtime_admission import child_env
from hunyuan15_staged_runtime import install_verified

EXPECTED = b"CP314 dependency imports verified. GPU and model inference not checked."


def inspect_imports(exe, slot):
    worker = Path(__file__).resolve().with_name("hunyuan15_cp314_imports.py")
    try:
        result = run_external([str(exe), "-I", "-B", str(worker), "--slot", str(slot)],
                              cwd=worker.parent, env=child_env(), capture_output=True,
                              timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return False
    lines = result.stdout.splitlines()
    return result.returncode == 0 and bool(lines) and lines[-1] == EXPECTED


def inspect_cached_wheels(default_root, assets, base_python, *, verify=verify_python_abi,
                          inspect=inspect_imports):
    """Try the fixed, already-downloaded packages without publishing the venv."""
    base = Path(default_root)
    if not base.is_absolute():
        raise ValueError("An absolute path to the default Dev runtime is required.")
    root = profile_root(base)
    wheels, slots = root / "wheels", root / "slots"
    if any(p.resolve() != p for p in (wheels, slots)):
        raise ValueError("The CP314 wheelhouse or slot directory is redirected.")
    verify(base_python)
    sources = wheel_manifest(assets)
    lock = {name: row["sha256"] for name, row in sources.items()}
    return install_verified(root, base_python, wheels, lock, inspect_imports=inspect)
