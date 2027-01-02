"""Standalone Dev CP314 interpreter ABI check. Never sets runtime readiness."""
import argparse
import json
import os
from pathlib import Path
import subprocess

_CHILD = r"""
import json, struct, sys, sysconfig
print(json.dumps({
    "implementation": sys.implementation.name,
    "version": list(sys.version_info[:2]),
    "platform": sys.platform,
    "build_platform": sysconfig.get_platform(),
    "pointer_bits": struct.calcsize("P") * 8,
    "free_threaded": bool(sysconfig.get_config_var("Py_GIL_DISABLED") or 0),
}))
"""
_EXPECTED = {"implementation": "cpython", "version": [3, 14],
             "platform": "win32", "build_platform": "win-amd64",
             "pointer_bits": 64, "free_threaded": False}


class AbiError(ValueError):
    """A selected interpreter could not prove that it matches the Dev profile."""


def verify_python_abi(executable, *, launch=subprocess.run):
    exe = Path(executable)
    if not exe.is_absolute() or not exe.is_file():
        raise AbiError("An existing absolute Python executable path is required.")
    # Keep Windows SystemRoot and other OS variables, but not user Python settings.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
    try:
        child = launch([str(exe), "-I", "-S", "-B", "-c", _CHILD],
                       cwd=exe.parent, env=env, timeout=12, stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise AbiError("Python ABI check timed out.") from None
    except OSError:
        raise AbiError("The selected Python could not be launched.") from None
    if child.returncode != 0 or len(child.stdout) > 4096:
        raise AbiError("No valid Python ABI response.")
    try:
        actual = json.loads(child.stdout)
    except (ValueError, UnicodeError):
        raise AbiError("No valid Python ABI response.") from None
    # JSON encoding comparison also rejects bools/floats in numeric fields.
    if json.dumps(actual, sort_keys=True) != json.dumps(_EXPECTED, sort_keys=True):
        raise AbiError("Expected standard Windows x64 CPython 3.14 (not free-threaded).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, help="absolute path to the selected Python executable")
    args = parser.parse_args(argv)
    try:
        verify_python_abi(args.python)
    except AbiError as exc:
        parser.exit(2, f"{exc}\n")
    print("Python ABI verified. Dependencies and GPU not checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
