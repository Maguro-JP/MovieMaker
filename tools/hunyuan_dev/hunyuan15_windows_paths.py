"""Read-only discovery of PythonCore CPython installations; see PEP 514."""
from pathlib import Path, PureWindowsPath
import ntpath


def default_windows_root(environ):
    app_data = PureWindowsPath(environ.get("LOCALAPPDATA", ""))
    if not app_data.is_absolute() or not app_data.drive or app_data.drive.startswith("\\\\"):
        return None
    return app_data / "MovieMaker-Hunyuan-Dev"


def _query(reg, key, name):
    try:
        value, kind = reg.QueryValueEx(key, name)
    except FileNotFoundError:
        return None
    if kind != reg.REG_SZ or not isinstance(value, str) or not value.strip():
        raise ValueError("invalid PythonCore registration")
    return value


def pythoncore_paths(reg):
    """Only native 64-bit registry views for the specific supported version."""
    key_name = r"Software\Python\PythonCore\3.12\InstallPath"
    seen = set()
    for hive in (reg.HKEY_CURRENT_USER, reg.HKEY_LOCAL_MACHINE):
        try:
            with reg.OpenKey(hive, key_name, 0, reg.KEY_READ | reg.KEY_WOW64_64KEY) as key:
                try:
                    args, kind = reg.QueryValueEx(key, "ExecutableArguments")
                except FileNotFoundError:
                    pass
                else:
                    # The stock CPython entry needs no launch arguments.
                    if kind != reg.REG_SZ or (not isinstance(args, str) or args.strip()):
                        continue
                exe = _query(reg, key, "ExecutablePath")
                if exe is None:
                    root = _query(reg, key, "")
                    if root is None:
                        continue
                    exe = str(PureWindowsPath(root) / "python.exe")
        except (OSError, ValueError):
            continue
        path = PureWindowsPath(exe)
        if (not path.is_absolute() or path.drive.startswith("\\\\")
                or path.name.casefold() != "python.exe" or ".." in path.parts):
            continue
        norm = ntpath.normcase(str(path))
        if norm not in seen:
            seen.add(norm)
            yield path


def choose_python(override, candidates, check, *, to_path=Path):
    if override is not None:
        path = to_path(override)
        return path if path.is_absolute() and check(path) else None
    for path in candidates:
        exe = to_path(path)
        if exe.is_absolute() and check(exe):
            return exe
    return None
