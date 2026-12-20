"""Unwired CPython 3.14 Windows x64 profile for HunyuanVideo Dev.

The existing 3.12 launcher never imports this module. This module does not
discover or launch Python, download dependencies, or declare GPU readiness.
"""
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

PROFILE = "cp314-win-amd64-cu128"
PACKAGE_COUNT = 40
ARCHIVE_BYTES = 2_950_204_452
PINS = {"torch": "2.9.1+cu128", "torchvision": "0.24.1+cu128",
        "diffusers": "0.37.1", "transformers": "4.57.6"}


def profile_root(default_root):
    """Return an explicit sibling namespace; never return or write the old root."""
    old = Path(default_root).resolve()
    if not old.name:
        raise ValueError("The default runtime root must not be a volume root.")
    new = old.with_name(old.name + "-" + PROFILE)
    if new.resolve() != new:
        raise ValueError("The experimental runtime root must not be redirected.")
    return new


def wheel_manifest(assets):
    """Read only the CP314 asset; missing/invalid assets never fall back to CP312."""
    with (Path(assets) / "windows_runtime_cp314.json").open(encoding="utf-8") as f:
        entries = json.load(f)
    if not isinstance(entries, dict) or len(entries) != PACKAGE_COUNT:
        raise ValueError("Invalid CP314 wheel manifest count.")
    for name, row in entries.items():
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*\.whl", name)
            or "-cp312-" in name or not isinstance(row, dict)
            or set(row) != {"url", "sha256", "size"}
            or not isinstance(row["sha256"], str)
            or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"])
            or type(row["size"]) is not int or row["size"] <= 0
            or not isinstance(row["url"], str)):
            raise ValueError("Invalid CP314 wheel entry.")
        url = urlsplit(row["url"])
        if (url.scheme != "https" or url.netloc not in
            {"files.pythonhosted.org", "download-r2.pytorch.org"}
            or url.query or url.fragment
            or unquote(url.path.rsplit("/", 1)[-1]) != name):
            raise ValueError("Invalid CP314 wheel URL.")
    if sum(row["size"] for row in entries.values()) != ARCHIVE_BYTES:
        raise ValueError("Invalid CP314 archive byte total.")
    for package, version in PINS.items():
        if not any(name.startswith(f"{package}-{version}-") for name in entries):
            raise ValueError("Required CP314 wheel pin missing.")
    return entries
