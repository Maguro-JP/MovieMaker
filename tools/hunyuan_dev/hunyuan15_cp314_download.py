"""Explicit CP314 Dev download stage; never creates a venv or active marker."""
from pathlib import Path

from hunyuan15_cp314_abi import verify_python_abi
from hunyuan15_cp314_profile import profile_root, wheel_manifest
from hunyuan15_fetch_runtime import acquire


def download_wheels(default_root, assets, base_python, *, cancel=None, progress=None,
                    byte_progress=None, verify=verify_python_abi, fetch=acquire):
    """Validate the explicit interpreter and download to an isolated wheelhouse.

    Return the profile root, verified wheelhouse and wheel hashes for a later
    installer. A successful download is not dependency or GPU readiness.
    """
    if cancel is not None and cancel():
        raise InterruptedError("CP314 download cancelled.")
    base = Path(default_root)
    if not base.is_absolute():
        raise ValueError("An absolute path to the default Dev runtime is required.")
    root = profile_root(base)
    wheelhouse = root / "wheels"
    if wheelhouse.resolve() != wheelhouse:
        raise ValueError("The CP314 wheelhouse must not be redirected.")
    verify(base_python)
    sources = wheel_manifest(assets)
    hashes = fetch(wheelhouse, sources, sizes={name: row["size"] for name, row in sources.items()},
                   cancel=cancel, progress=progress, byte_progress=byte_progress)
    return root, wheelhouse, hashes
