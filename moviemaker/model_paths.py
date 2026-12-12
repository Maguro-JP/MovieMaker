"""AtelIer と共通の Hugging Face モデル置き場を決める。"""
from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath


def shared_hub_dir(env=None, *, windows=None) -> str | None:
    """明示した LLM_HOME を優先し、Windows はシステムドライブを使う。

    Windows 以外で指定がない場合は Hugging Face 標準の場所を変えない。
    ここではフォルダーやファイルを作成・移動・削除しない。
    """
    env = os.environ if env is None else env
    if windows is None:
        windows = os.name == "nt"
    root = env.get("LLM_HOME")
    if root:
        return str((PureWindowsPath(root) if windows else Path(root).expanduser()) / "huggingface")
    if windows:
        drive = env.get("SystemDrive") or "C:"
        return str(PureWindowsPath(drive + "\\") / "LLM" / "huggingface")
    return None
