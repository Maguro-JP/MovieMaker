"""AtelIer と共通の Hugging Face モデル置き場を決める。

置き場の正本は AtelIer の設定（atelier/files/paths.py）。AtelIer の設定で
選んだ模型の置き場（places.json の model_dir）を最初に見て、無ければ
LLM_HOME、次に Windows の既定の順に決める。AtelIer 側で保存先を変えれば、
こちらも次に読むときに同じ場所を見る。
"""
from __future__ import annotations

import json
import os
from pathlib import Path, PureWindowsPath


def hub_folder(env=None) -> Path:
    """モデルを置く所。共有の保存先が決まっていなければ、Hugging Face の標準の場所。"""
    env = os.environ if env is None else env
    home = env.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    return Path(shared_hub_dir(env) or env.get("HF_HUB_CACHE") or Path(home) / "hub")


def spare_hubs(env=None) -> tuple[Path, ...]:
    """hub_folder に書けない PC で、代わりにモデルを置く場所。どちらも利用者のフォルダーの中なので、管理者の許可が要らない。

    ここでは場所を並べるだけにする。書けるかは、取得を始めるときに、実際に書いて試す（video_model_store）。
    """
    env = os.environ if env is None else env
    local = env.get("LOCALAPPDATA")
    found = [Path(local) / "MovieMaker" / "models"] if local else []
    try:
        found.append(Path.home() / ".moviemaker" / "models")
    except RuntimeError:
        pass  # 利用者のフォルダーが決まらない環境
    return tuple(found)


def _places_file(env, windows):
    """AtelIer の設定ファイル（places.json）の場所。AtelIer の data_home と同じ決め方。

    ATELIER_HOME > Windows の ProgramData の順。どちらでも決まらない環境では
    None（AtelIer の設定は読めないので、従来の決め方に落とす）。
    """
    home = env.get("ATELIER_HOME")
    if home:
        base = PureWindowsPath(home) if windows else Path(home).expanduser()
        return base / "places.json"
    if windows:
        data = env.get("ProgramData") or "C:\\ProgramData"
        return PureWindowsPath(data) / "AtelIer" / "places.json"
    return None


def _chosen_model_dir(env, windows, places_file=None) -> str:
    """AtelIer の設定で選ばれた模型の置き場。読めない・未設定なら空文字。

    AtelIer の chosen_model_dir と同じ読み方（utf-8-sig、model_dir キー）。
    ここではフォルダーやファイルを作成・移動・削除しない。
    """
    path = places_file if places_file is not None else _places_file(env, windows)
    if path is None:
        return ""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ""
    return str(data.get("model_dir") or "") if isinstance(data, dict) else ""


def shared_hub_dir(env=None, *, windows=None, places_file=None) -> str | None:
    """AtelIer の設定で選んだ所を優先し、Windows はシステムドライブを使う。

    優先順位は AtelIer の llm_home と同じ（設定で選んだ所 > LLM_HOME >
    Windows の既定）。設定を先にするのは、ほかのアプリが残した LLM_HOME に
    引っ張られて、利用者が選んだ所が使われなかったのを避けるため。
    Windows 以外で指定がない場合は Hugging Face 標準の場所を変えない。
    ここではフォルダーやファイルを作成・移動・削除しない。
    """
    env = os.environ if env is None else env
    if windows is None:
        windows = os.name == "nt"
    chosen = _chosen_model_dir(env, windows, places_file)
    if chosen:
        return str((PureWindowsPath(chosen) if windows else Path(chosen).expanduser()) / "huggingface")
    root = env.get("LLM_HOME")
    if root:
        return str((PureWindowsPath(root) if windows else Path(root).expanduser()) / "huggingface")
    if windows:
        drive = env.get("SystemDrive") or "C:"
        return str(PureWindowsPath(drive + "\\") / "LLM" / "huggingface")
    return None
