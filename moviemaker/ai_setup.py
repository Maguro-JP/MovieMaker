"""任意の初回セットアップと、実モデルの短い合格確認を分ける。"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
from types import MappingProxyType

from . import managed_runtime as runtime
from . import runtime_extractor as extractor
from . import standalone_runtime_archive as archives
from . import video_model_store as models
from .atomic_output import atomic_output
from .comfy_video import standalone_image_video, standalone_text_video
from .frames import Frame
from .model_paths import shared_hub_dir
from .runtime_install import install_runtime
from .video_preflight import _driver_tool
from .video_backends import BACKENDS, DEFAULT_BACKEND, HUNYUAN_T2V, HUNYUAN_I2V, IMAGE_BACKENDS, TEXT_BACKENDS, WAN21_T2V, WAN21_PROFILE
from .minimax_h3_candidate import MINIMAX_H3_LOCAL, MINIMAX_H3_TEXT, TEXT_SIZE, VIDEO_FRAMES as H3_FRAMES, VIDEO_FPS as H3_FPS

DOWNLOAD_BYTES = archives.ASSET_BYTES + models.TOTAL_BYTES + extractor.SIZE
RUNTIME_ALLOWANCE = 9 * 1024**3
NATIVE_VIDEO_PROFILE = MappingProxyType(dict(width=480, height=288, frames=25, fps=12, steps=20))


def video_profile(model_id):
    if model_id == WAN21_T2V:
        return dict(WAN21_PROFILE)
    if model_id in (MINIMAX_H3_LOCAL, MINIMAX_H3_TEXT):
        return dict(width=TEXT_SIZE[0], height=TEXT_SIZE[1], frames=H3_FRAMES, fps=H3_FPS, steps=20)
    if model_id == HUNYUAN_I2V:
        return dict(width=832, height=480, frames=25, fps=24, steps=12)
    if model_id == HUNYUAN_T2V:
        return dict(width=832, height=480, frames=25, fps=24, steps=50)
    return dict(NATIVE_VIDEO_PROFILE)


class SetupError(RuntimeError):
    pass


@dataclass(frozen=True)
class Device:
    name: str
    driver: str
    uuid: str
    memory_mib: int
    free_mib: int


@dataclass(frozen=True)
class Setup:
    local_app_data: Path
    cache: Path
    device: Device
    model_id: str = DEFAULT_BACKEND


def _device_scan():
    tool = _driver_tool()
    if tool is None:
        return ()
    try:
        result = subprocess.run(
            [tool, "--query-gpu=name,driver_version,uuid,memory.total,memory.free",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, errors="replace",
            timeout=4, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return ()
    if result.returncode:
        return ()
    import csv
    devices = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 5:
            continue
        name, driver, uuid, memory, free = row
        try:
            mib, spare = int(memory), int(free)
            major = int(driver.split(".", 1)[0])
        except ValueError:
            continue
        # Eligibility to attempt a real smoke, never a claim of support.
        if (name.strip() and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid)
                and major >= 580 and mib >= 8000
                and 7200 <= spare <= mib):
            devices.append(Device(name.strip(), driver, uuid, mib, spare))
    return tuple(devices)


def _existing_anchor(path):
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def inspect_setup(*, local_app_data=None, cache=None, model_id=DEFAULT_BACKEND):
    """Read-only. No directories, downloads, install, or processes other than driver query."""
    if model_id not in BACKENDS:
        raise SetupError("選択した動画モデルに対応していません。")
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise SetupError("この動画モデルの候補はWindows x64用です。通常の編集は使えます。")
    devices = _device_scan()
    if not devices:
        raise SetupError("対応を試せるNVIDIA GPU、ドライバー、空きVRAMを確認できません。")
    base = local_app_data or os.environ.get("LOCALAPPDATA")
    model_cache = cache or shared_hub_dir()
    if not base or not model_cache or any(not Path(p).is_absolute() for p in (base, model_cache)):
        raise SetupError("実行環境またはモデルの保存先を確認できません。")
    base, model_cache = Path(base).resolve(), Path(model_cache).resolve()
    default = Setup(base, model_cache, max(devices, key=lambda x: x.free_mib), model_id)
    try:
        receipt = _read_receipt(default)
    except (OSError, ValueError):
        return default
    # Free memory changes independently on each GPU. Keep the already
    # checked device if still eligible and the entire recorded setup matches.
    for device in devices:
        candidate = Setup(base, model_cache, device, model_id)
        if receipt == _record_key(candidate):
            return candidate
    return default


def _runtime_already_installed(plan):
    try:
        runtime._verified_runtime(runtime.runtime_directory(plan.local_app_data))
        return True
    except runtime.RuntimeUnavailable:
        return False


def _size_matches(path, expected):
    try:
        info = path.lstat()
        return not path.is_symlink() and path.is_file() and info.st_size == expected
    except OSError:
        return False


def _model_options(plan):
    if getattr(plan, "model_id", DEFAULT_BACKEND) == DEFAULT_BACKEND:
        return {}
    return {"manifest": BACKENDS[getattr(plan, "model_id", DEFAULT_BACKEND)]}


def _model_files(plan):
    return models.FILES if getattr(plan, "model_id", DEFAULT_BACKEND) == DEFAULT_BACKEND else BACKENDS[getattr(plan, "model_id", DEFAULT_BACKEND)].files


def _model_revision(model_id):
    return models.REVISION if model_id == DEFAULT_BACKEND else BACKENDS[model_id].revision


def _need_space(plan):
    locations = {}
    runtime_bytes = 0
    if not _runtime_already_installed(plan):
        _, archive = archives._location(plan.local_app_data)
        runtime_bytes = RUNTIME_ALLOWANCE + extractor.SIZE
        if not _size_matches(archive, archives.ASSET_BYTES):
            runtime_bytes += archives.ASSET_BYTES
    snapshot = models.snapshot_root(plan.cache, **_model_options(plan))
    try:
        pending = tuple(f for f in _model_files(plan) if not _size_matches(models._location(snapshot, f), f.size))
        models.check_volume_support(snapshot, pending)
    except models.ModelStoreError as exc:
        raise SetupError(str(exc)) from exc
    model_bytes = sum(f.size for f in pending)
    amounts = [(plan.local_app_data, runtime_bytes), (plan.cache, model_bytes)]
    for path, amount in amounts:
        anchor = _existing_anchor(path)
        drive = os.path.normcase(anchor.drive)
        chosen, need = locations.get(drive, (anchor, 0))
        locations[drive] = chosen, need + amount
    for anchor, need in locations.values():
        if shutil.disk_usage(anchor).free < need:
            raise SetupError(f"取得と展開に必要な空き容量がありません: {anchor}（{need:,} バイト）")


def _consent(asset, revision, model_id=DEFAULT_BACKEND):
    if type(asset) is not int or asset != archives.ASSET_ID or model_id not in BACKENDS or revision != _model_revision(model_id):
        raise SetupError("表示された版と容量の取得を、利用者が明示的に承認してください。")


def _readiness_path(plan):
    return runtime.runtime_directory(plan.local_app_data) / ("moviemaker-first-run.json" if getattr(plan, "model_id", DEFAULT_BACKEND) == DEFAULT_BACKEND
            else f"moviemaker-first-run-{getattr(plan, 'model_id', DEFAULT_BACKEND)}.json")


def _record_key(plan):
    return {"profile": runtime.PROFILE, "runtime": runtime.RELEASE,
            "model": _model_revision(getattr(plan, "model_id", DEFAULT_BACKEND)), "device": plan.device.name, "driver": plan.device.driver,
            "gpu": plan.device.uuid,
            "cache": str(plan.cache), "probe": ("wan-native-profile-v2" if getattr(plan, "model_id", DEFAULT_BACKEND) == DEFAULT_BACKEND else getattr(plan, "model_id", DEFAULT_BACKEND)),
            "generation": video_profile(getattr(plan, "model_id", DEFAULT_BACKEND))}


def setup_and_check(*, confirmed_asset_id, confirmed_model_revision, local_app_data=None,
                    cache=None, cancelled=None, progress=None, model_id=DEFAULT_BACKEND):
    """The only first-run path that marks this PC ready; never substitutes a demo."""
    _consent(confirmed_asset_id, confirmed_model_revision, model_id)
    options = {} if model_id == DEFAULT_BACKEND else {"model_id": model_id}
    plan = inspect_setup(local_app_data=local_app_data, cache=cache, **options)
    _need_space(plan)

    def check_cancel():
        if cancelled and cancelled():
            raise SetupError("AI動画のセットアップを中止しました。")

    def phase(name, done=0, total=0):
        check_cancel()
        if progress:
            progress(name, done, total)

    if not _runtime_already_installed(plan):
        phase("実行環境を取得")
        archives.download_runtime_archive(confirmed_asset_id=confirmed_asset_id, local_app_data=plan.local_app_data,
                                          progress=lambda done, total: phase("実行環境を取得", done, total),
                                          cancel=cancelled)
        phase("公式の展開ツールを確認")
        extractor.obtain(confirmed_asset_id=confirmed_asset_id, local_app_data=plan.local_app_data, cancel=cancelled)
        phase("実行環境を展開")
        install_runtime(confirmed_asset_id=confirmed_asset_id, local_app_data=plan.local_app_data, cancel=cancelled)
    phase("モデルを取得")
    models.download_video_files(confirmed_revision=confirmed_model_revision, cache=plan.cache,
                                progress=lambda file, done, total: phase(file.path, done, total),
                                cancel=cancelled, **_model_options(plan))
    phase("短いAI動画で動作確認")
    with tempfile.TemporaryDirectory(prefix="moviemaker-ai-check-") as tmp:
        output = Path(tmp) / "check.mp4"
        profile = video_profile(model_id)
        common = dict(local_app_data=plan.local_app_data, cache=plan.cache,
                      cancelled=cancelled, progress=phase, cuda_uuid=plan.device.uuid, seed=7)
        if model_id in IMAGE_BACKENDS - TEXT_BACKENDS:
            # Synthetic high-contrast red ball and grass; no image download is required.
            w, h = profile.pop("width"), profile.pop("height")
            sky, grass, ball = bytes((96, 176, 225)), bytes((99, 160, 69)), bytes((223, 58, 54))
            data = b"".join(ball if (x-3*w//5)**2 + (y-3*h//5)**2 < (h//8)**2
                            else sky if y < h//2 else grass for y in range(h) for x in range(w))
            prompt = "A red ball rolls left along the grass. The camera stays still."
            if model_id == MINIMAX_H3_LOCAL:
                prompt += " The soundtrack has the soft rustle of grass."
            standalone_image_video(prompt, Frame(w, h, data), output, **common, **profile, **options)
        else:
            prompt = "A red toy car rolls downhill from right to left in daylight."
            if model_id == MINIMAX_H3_TEXT:
                prompt += " The soundtrack has the light rattle of its wheels."
            standalone_text_video(prompt, output, **common, **profile, **options)
        if not output.is_file():
            raise SetupError("テスト動画が作られなかったため、使用可能にしません。")
    check_cancel()
    receipt = _readiness_path(plan)
    atomic_output(receipt, lambda tmp: Path(tmp).write_text(
        json.dumps(_record_key(plan), ensure_ascii=False), encoding="utf-8"), suffix=".json")
    return plan



def download_models_only(*, confirmed_model_revision, cache=None, cancelled=None, progress=None):
    """Weights only, after visible opt-in. Installation readiness is never set here."""
    if confirmed_model_revision != models.REVISION:
        raise SetupError("表示された動画モデルと容量の取得を確認してください。")
    selected = cache or shared_hub_dir()
    if not selected or not Path(selected).is_absolute():
        raise SetupError("モデルの保存先を確認できません。")
    return models.download_video_files(
        confirmed_revision=confirmed_model_revision,
        cache=selected, cancel=cancelled, progress=progress,
    )


def checked_setup(*, local_app_data=None, cache=None, model_id=DEFAULT_BACKEND):
    """A changed model, device, driver, or runtime requires a new actual check."""
    options = {} if model_id == DEFAULT_BACKEND else {"model_id": model_id}
    return validate_setup(inspect_setup(local_app_data=local_app_data, cache=cache, **options))


def _read_receipt(plan):
    path = _readiness_path(plan)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8192:
        raise ValueError("missing receipt")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_setup(plan):
    try:
        runtime._verified_runtime(runtime.runtime_directory(plan.local_app_data))
        data = _read_receipt(plan)
    except (runtime.RuntimeUnavailable, OSError, ValueError) as exc:
        raise SetupError("このPCでのAI動画の動作確認がまだ済んでいません。") from exc
    if data != _record_key(plan):
        raise SetupError("モデル・実行環境・GPUが変更されたため、AI動画の動作確認が必要です。")
    try:
        root = models.snapshot_root(plan.cache, **_model_options(plan))
        if any(not _size_matches(models._location(root, f), f.size) for f in _model_files(plan)):
            raise SetupError("必要な動画モデルが移動されたか、足りません。セットアップで確認してください。")
    except (OSError, models.ModelStoreError) as exc:
        raise SetupError("動画モデルの保存先を確認できません。") from exc
    return plan
