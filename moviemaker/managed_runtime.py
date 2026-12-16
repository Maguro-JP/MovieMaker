"""MovieMaker の領域からだけ、検証済み動画エンジンの起動を組み立てる。

公式ランタイムの導入・子プロセス管理はこのモジュールの外で行う。
外部で起動済みの ComfyUI や、PATH の Python を探す経路は持たない。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat


RELEASE = "v0.48.0"
ARCHIVE_BYTES = 2_049_102_226
ARCHIVE_SHA256 = "66356e4e1bf2271f1198c52c6b4260ed6efbc7b606c951aac53df21ab41d3d08"
ARCHIVE_URL = ("https://github.com/Comfy-Org/ComfyUI/releases/download/v0.48.0/"
               "ComfyUI_windows_portable_nvidia.7z")
PROFILE = "wan22-nvidia-win-x64"
PYTHON = "python_embeded/python.exe"
MAIN = "ComfyUI/main.py"


class RuntimeUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class StartPlan:
    arguments: tuple[str, ...]
    working_dir: Path
    env: dict[str, str]
    model_config: bytes


def runtime_directory(local_app_data=None) -> Path:
    base = local_app_data or os.environ.get("LOCALAPPDATA")
    if not base or not Path(base).is_absolute():
        raise RuntimeUnavailable("MovieMakerの実行環境の置き場を確認できません。")
    return Path(base) / "MovieMaker" / "engines" / PROFILE / RELEASE


def _checked_path(anchor, relative):
    current = anchor
    for part in Path(relative).parts:
        current /= part
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or (getattr(info, "st_file_attributes", 0) & 0x400):
            raise RuntimeUnavailable("リンク先の実行ファイルは起動しません。")
    return current


def _fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(262144), b""):
            h.update(chunk)
    return h.hexdigest()


def _verified_runtime(root):
    try:
        info = root.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise RuntimeUnavailable("リンク先の実行環境は起動しません。")
        marker = _checked_path(root, "moviemaker-runtime.json")
        with marker.open(encoding="utf-8") as src:
            receipt = json.loads(src.read(16384))
        if (not isinstance(receipt, dict) or receipt.get("profile") != PROFILE
                or receipt.get("release") != RELEASE or receipt.get("archive_sha256") != ARCHIVE_SHA256
                or not isinstance(receipt.get("files"), dict)):
            raise RuntimeUnavailable("導入したMovieMaker実行環境の版を確認できません。")
        paths = [_checked_path(root, rel) for rel in (PYTHON, MAIN)]
        for path, rel in zip(paths, (PYTHON, MAIN)):
            expected = receipt["files"].get(rel)
            if (not isinstance(expected, str) or not path.is_file()
                    or not hmac.compare_digest(_fingerprint(path), expected)):
                raise RuntimeUnavailable("実行環境ファイルの照合に失敗しました。")
        return tuple(paths)
    except (OSError, ValueError) as exc:
        raise RuntimeUnavailable("MovieMakerが導入した実行環境が見つかりません。") from exc


def _environment(base, session):
    # Windows の実行に必要な項目だけを渡す。親シェルの認証・プロキシは引き継がない。
    keep = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "USERPROFILE",
            "LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMW6432"}
    env = {k.upper(): v for k, v in base.items() if k.upper() in keep}
    system_root = env.get("SYSTEMROOT", r"C:\Windows")
    env["PATH"] = str(Path(system_root) / "System32")
    env["TEMP"] = env["TMP"] = str(session / "temp")
    env["PYTHONNOUSERSITE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    return env


def start_plan(*, runtime_root, model_snapshot, session_root, port, environment=None, cuda_uuid=None,
               model_layout="split"):
    """明示したプライベートディレクトリとポートから起動情報を作る（起動はしない）。"""
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("有効なローカルポートを指定してください。")
    root, model, session = map(Path, (runtime_root, model_snapshot, session_root))
    if not all(p.is_absolute() for p in (root, model, session)):
        raise ValueError("管理用の絶対パスを指定してください。")
    python, script = _verified_runtime(root)
    if model_layout not in ("split", "minimax-h3"):
        raise ValueError("対応するモデル配置を確認できません。")
    prefix = "" if model_layout == "minimax-h3" else "split_files/"
    layout = {"moviemaker": {"base_path": str(model), **{
        part: prefix + part for part in ("diffusion_models", "text_encoders", "vae")}}}
    if model_layout == "split" and (model / "split_files" / "clip_vision").is_dir():
        layout["moviemaker"]["clip_vision"] = "split_files/clip_vision"
    model_config = json.dumps(layout, ensure_ascii=False, indent=2).encode("utf-8")
    arguments = (
        str(python), "-s", str(script),
        "--listen", "127.0.0.1", "--port", str(port),
        "--disable-auto-launch", "--offline", "--disable-all-custom-nodes",
        "--disable-assets", "--disable-metadata",
        "--input-directory", str(session / "input"), "--output-directory", str(session / "output"),
        "--temp-directory", str(session / "temp"), "--user-directory", str(session / "user"),
        "--extra-model-paths-config", str(session / "models.json"),
    )
    env = _environment(os.environ if environment is None else environment, session)
    if cuda_uuid is not None:
        if not isinstance(cuda_uuid, str) or not re.fullmatch(
                r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", cuda_uuid):
            raise ValueError("GPUの識別情報が無効です。")
        env["CUDA_VISIBLE_DEVICES"] = cuda_uuid
    return StartPlan(arguments, script.parent, env, model_config)
