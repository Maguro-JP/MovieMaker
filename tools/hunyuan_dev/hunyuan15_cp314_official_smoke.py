"""Opt-in Windows wheel installation smoke, with no model or GPU access."""
import argparse
import json
from pathlib import Path
import tempfile

from hunyuan15_cp314_download import download_wheels
from hunyuan15_cp314_profile import PACKAGE_COUNT
from hunyuan15_cp314_stage import inspect_cached_wheels

CHECK = "hunyuan15-cp314-official-dependencies-v1"


def check_dependencies(base_python, *, fetch=download_wheels, inspect=inspect_cached_wheels,
                       log=print):
    assets = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="hunyuan15-cp314-check-") as temp:
        default = Path(temp).resolve() / "default-dev"
        default.mkdir()
        old = default / "hunyuan15-active.json"
        old.write_text("Existing runtime must remain untouched", encoding="utf-8")
        root, _, hashes = fetch(default, assets, base_python,
                                progress=lambda i, n, filename, status: log(
                                    f"Wheel {i}/{n}: {filename} ({status})"))
        state = inspect(default, assets, base_python)
        if len(hashes) != PACKAGE_COUNT or not isinstance(state, dict) or (
            state.get("imports_verified") is not True or state.get("ready") is not False
        ):
            raise RuntimeError("Both Hunyuan pipeline dependency imports must pass without activation.")
        if (old.read_text(encoding="utf-8") != "Existing runtime must remain untouched"
                or (root / "hunyuan15-active.json").exists()
                or any((root / "slots").iterdir())):
            raise RuntimeError("Dependency inspection must not activate or retain a test slot.")
        return {"check": CHECK, "wheels": PACKAGE_COUNT, "imports_verified": True,
                "gpu_tested": False, "model_weights_tested": False, "activated": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, help="absolute CPython 3.14 Windows x64 executable")
    args = parser.parse_args(argv)
    print(json.dumps(check_dependencies(args.python), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
