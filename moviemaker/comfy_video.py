"""App-owned Wan 2.2 video worker. No external or discovered backend."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager, suppress
import errno
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import socket
import subprocess
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from . import managed_runtime
from .video_model_store import ModelDownloadCancelled, verify_video_files
from .video_backends import BACKENDS, DEFAULT_BACKEND, IMAGE_BACKENDS, TEXT_BACKENDS
from .minimax_h3_candidate import (MINIMAX_H3_LOCAL, MINIMAX_H3_MANIFEST,
                                   VIDEO_FRAMES as H3_FRAMES, VIDEO_FPS as H3_FPS)
from .windows_child import independent_popen


class VideoEngineError(RuntimeError):
    pass


class VideoCancelled(VideoEngineError):
    pass


UNET = "wan2.2_ti2v_5B_fp16.safetensors"
CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan2.2_vae.safetensors"
OUTPUT_NODE = "12"
REQUIRED_MODELS = {"UNETLoader": ("unet_name", UNET),
                   "CLIPLoader": ("clip_name", CLIP),
                   "VAELoader": ("vae_name", VAE)}
NODES = ("UNETLoader", "CLIPLoader", "VAELoader", "ModelSamplingSD3",
         "CLIPTextEncode", "Wan22ImageToVideoLatent", "KSampler", "VAEDecode",
         "CreateVideo", "SaveVideo")
MAX_JSON = 8 * 1024**2


def workflow(prompt, *, negative="", seed=7, width=480, height=288, frames=25, fps=12, steps=20):
    """Generate a built-in-only graph derived from the official Wan 2.2 TI2V topology."""
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
        raise ValueError("動画の指示は1〜4000文字にしてください。")
    if not isinstance(negative, str) or len(negative) > 4000:
        raise ValueError("除外する内容は4000文字以内にしてください。")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("シードが指定範囲外です。")
    if type(width) is not int or type(height) is not int or any(
            not 192 <= a <= 832 or a % 32 for a in (width, height)):
        raise ValueError("幅と高さは192〜832の32の倍数にしてください。")
    if type(frames) is not int or not 17 <= frames <= 81 or (frames - 1) % 4:
        raise ValueError("フレーム数は17〜81で、4の倍数に1を足した値にしてください。")
    if type(fps) is not int or not 8 <= fps <= 24 or type(steps) is not int or not 4 <= steps <= 28:
        raise ValueError("FPSまたは生成ステップが指定範囲外です。")
    graph = {}
    def add(number, node_type, **inputs):
        key = str(number)
        graph[key] = {"class_type": node_type, "inputs": inputs}
        return [key, 0]

    net = add(1, "UNETLoader", unet_name=UNET, weight_dtype="default")
    clip = add(2, "CLIPLoader", clip_name=CLIP, type="wan", device="default")
    vae = add(3, "VAELoader", vae_name=VAE)
    model = add(4, "ModelSamplingSD3", model=net, shift=8.0)
    pos = add(5, "CLIPTextEncode", clip=clip, text=prompt.strip())
    neg = add(6, "CLIPTextEncode", clip=clip, text=negative)
    latent = add(7, "Wan22ImageToVideoLatent", vae=vae, width=width, height=height,
                 length=frames, batch_size=1)
    samples = add(8, "KSampler", model=model, positive=pos, negative=neg, latent_image=latent,
                  seed=seed, steps=steps, cfg=5.0, sampler_name="uni_pc", scheduler="simple", denoise=1.0)
    images = add(9, "VAEDecode", vae=vae, samples=samples)
    video = add(10, "CreateVideo", images=images, fps=fps)
    add(OUTPUT_NODE, "SaveVideo", video=video, filename_prefix="MovieMaker/creation",
        format="mp4", **{"format.codec": "h264"})
    return graph


def _check_cancel(cancel):
    if cancel and cancel():
        raise VideoCancelled("動画生成を中止しました。")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise VideoEngineError("内蔵エンジンからのリダイレクトを拒否しました。")


class _LocalAPI:
    def __init__(self, port, owned):
        self.base = f"http://127.0.0.1:{port}"
        self.owned = owned
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def json(self, path, payload=None):
        # The public caller cannot provide an arbitrary destination hostname.
        if not self.owned():
            raise VideoEngineError("MovieMakerが起動した動画エンジンを確認できません。")
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(req, timeout=5) as response:
                raw = response.read(MAX_JSON + 1)
            if len(raw) > MAX_JSON:
                raise VideoEngineError("内蔵エンジンの応答が大きすぎます。")
            return json.loads(raw)
        except (URLError, TimeoutError, ValueError) as exc:
            raise VideoEngineError("内蔵エンジンが正常に応答しません。") from exc


def _dynamic_combo_option(spec, key):
    """Read the v0.48.0 /object_info V1 projection of a dynamic V3 combo."""
    if (not isinstance(spec, (list, tuple)) or len(spec) != 2
            or spec[0] != "COMFY_DYNAMICCOMBO_V3" or not isinstance(spec[1], dict)):
        return None
    options = spec[1].get("options", [])
    if not isinstance(options, list):
        return None
    return next((option for option in options
                 if isinstance(option, dict) and option.get("key") == key), None)


def _preflight(api, graph=None):
    requirements = REQUIRED_MODELS
    nodes = NODES
    if graph is not None:
        output = graph.get(OUTPUT_NODE, {})
        if output.get("class_type") != "SaveVideo" or any(
                output.get("inputs", {}).get(key) != value
                for key, value in (("format", "mp4"), ("format.codec", "h264"))):
            raise VideoEngineError("動画モデルが必要なMP4/H.264出力を定義していません。")
    if graph is not None and not any(
            node.get("class_type") == "Wan22ImageToVideoLatent" for node in graph.values()):
        loaders = {"UNETLoader": ("unet_name",), "DualCLIPLoader": ("clip_name1", "clip_name2"),
                   "VAELoader": ("vae_name",), "CLIPVisionLoader": ("clip_name",),
                   "CLIPLoader": ("clip_name", "type")}
        requirements = {}
        for node in graph.values():
            kind = node["class_type"]
            for field in loaders.get(kind, ()):
                selected = node.get("inputs", {}).get(field)
                if not isinstance(selected, str) or not selected:
                    raise VideoEngineError(f"動画モデルの識別情報がありません: {kind}.{field}")
                requirements.setdefault(kind, []).append((field, selected))
        nodes = tuple(dict.fromkeys(n["class_type"] for n in graph.values()))
    for name in nodes:
        response = api.json("/object_info/" + name)
        node = response.get(name) if isinstance(response, dict) else None
        if not isinstance(node, dict):
            raise VideoEngineError(f"内蔵ランタイムに必要な機能がありません: {name}")
        if name in requirements:
            fields = requirements[name]
            if fields and isinstance(fields[0], str):
                fields = (fields,)
            for field, filename in fields:
                node_options = node.get("input", {}).get("required", {}).get(field, [])
                if (not node_options or not isinstance(node_options[0], list)
                        or filename not in node_options[0]):
                    raise VideoEngineError(f"内蔵エンジンでモデルを確認できません: {filename}")
        elif name == "SaveVideo":
            fmt = node.get("input", {}).get("required", {}).get("format")
            mp4 = _dynamic_combo_option(fmt, "mp4")
            # The pinned runtime exposes codec inside its chosen container.
            # "codec" at the root is only a hidden legacy option and is not the
            # capability for MP4. API prompts select this child as format.codec.
            codec = (mp4 or {}).get("inputs", {}).get("required", {}).get("codec")
            if _dynamic_combo_option(codec, "h264") is None:
                raise VideoEngineError("内蔵エンジンがMP4/H.264書き出しに対応していません。")


def _result_path(history, request_id, output_dir):
    record = history.get(request_id) if isinstance(history, dict) else None
    if record is None:
        return None
    if not isinstance(record, dict):
        raise VideoEngineError("内蔵エンジンの作成結果を確認できません。")
    status = record.get("status")
    if not isinstance(status, dict) or status.get("status_str") == "error":
        raise VideoEngineError("内蔵エンジンの動画生成に失敗しました。")
    if status.get("completed") is not True:
        return None
    raw = record.get("outputs", {}).get(OUTPUT_NODE, {})
    items = raw.get("videos") or raw.get("images") if isinstance(raw, dict) else None
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        raise VideoEngineError("内蔵エンジンが動画ファイルを返しませんでした。")
    item = items[0]
    filename, subdir = item.get("filename"), item.get("subfolder", "")
    if (not isinstance(filename, str) or not isinstance(subdir, str)
            or item.get("type") != "output" or not filename.lower().endswith(".mp4")
            or "/" in filename or "\\" in filename or ":" in filename
            or "\\" in subdir or ":" in subdir):
        raise VideoEngineError("内蔵エンジンから予期しない保存先が返りました。")
    rel = PurePosixPath(subdir)
    if rel.is_absolute() or ".." in rel.parts:
        raise VideoEngineError("内蔵エンジンから予期しない保存先が返りました。")
    root = Path(output_dir).resolve()
    dest = (root / Path(*rel.parts) / filename).resolve()
    if not dest.is_relative_to(root) or not dest.is_file():
        raise VideoEngineError("専用作業フォルダーに完成した動画がありません。")
    return dest


def request_video(api, output_dir, graph, *, cancelled=None, timeout=3600, progress=None, poll_wait=1):
    """Run a graph through the already-owned worker; no unrelated output is accepted."""
    _check_cancel(cancelled)
    if progress:
        progress("内蔵エンジンとモデルを確認しています")
    _preflight(api, graph)
    _check_cancel(cancelled)
    submitted = api.json("/prompt", {"prompt": graph})
    request_id = submitted.get("prompt_id") if isinstance(submitted, dict) else None
    if not isinstance(request_id, str) or not re.fullmatch(r"[0-9a-fA-F-]{1,64}", request_id):
        raise VideoEngineError("内蔵エンジンは指示を受け付けませんでした。")
    if progress:
        progress("動画を生成しています")
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        _check_cancel(cancelled)
        result = _result_path(api.json("/history/" + request_id), request_id, output_dir)
        if result is not None:
            return result
        time.sleep(poll_wait)
    raise VideoEngineError("動画生成が時間内に完了しませんでした。")


# ComfyUI starts only after its process has been assigned to the application's Windows Job.
_BOOTSTRAP = (
    "import os, runpy, sys;"
    "sys.stdin.buffer.read(1)==b'\\x01' or sys.exit(96);"
    "target=sys.argv[1];sys.argv=sys.argv[1:];"
    "sys.path.insert(0,os.path.dirname(target));runpy.run_path(target,run_name='__main__')"
)


def _available_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as temporary:
        temporary.bind(("127.0.0.1", 0))
        return temporary.getsockname()[1]


def _listen_of(process, port):
    if process.poll() is not None:
        return False
    try:
        import psutil
    except ImportError as exc:
        raise VideoEngineError("MovieMakerのエンジン確認部品がありません。") from exc
    try:
        addresses = psutil.Process(process.pid).net_connections(kind="tcp")
    except psutil.Error:
        return False
    return any(conn.status == psutil.CONN_LISTEN and conn.laddr
               and conn.laddr.ip == "127.0.0.1" and conn.laddr.port == port
               for conn in addresses) and process.poll() is None


def _drain(stream, buffer, done):
    try:
        for chunk in iter(lambda: stream.readline(4096), b""):
            buffer.append(chunk)
    finally:
        done.set()


@contextmanager
def owned_engine(*, runtime_root, model_snapshot, session_root, cancelled=None,
                 timeout=100, runtime_config=None, cuda_uuid=None):
    """Start only a freshly created private child and stop all of its owned descendants."""
    # runtime_config is a test seam for real local protocol fixtures without running Windows binaries.
    from .windows_job import ProcessJob
    session = Path(session_root)
    for name in ("input", "output", "temp", "user"):
        (session / name).mkdir(parents=True, exist_ok=False)
    port = _available_port()
    config = runtime_config or managed_runtime.start_plan
    plan = config(runtime_root=runtime_root, model_snapshot=model_snapshot,
                  session_root=session, port=port, cuda_uuid=cuda_uuid)
    with (session / "models.json").open("xb") as config_output:
        config_output.write(plan.model_config)
    _check_cancel(cancelled)
    args = (*plan.arguments[:2], "-c", _BOOTSTRAP, *plan.arguments[2:])
    scope = ProcessJob()
    process = None
    drain = None
    messages = deque(maxlen=40)
    done = threading.Event()
    try:
        process = independent_popen(args, cwd=plan.working_dir, env=plan.env,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, shell=False,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        scope.assign(process)
        drain = threading.Thread(target=_drain, args=(process.stdout, messages, done),
                                 name="movie-runtime-log", daemon=True)
        drain.start()
        process.stdin.write(b"\x01")
        process.stdin.close()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            _check_cancel(cancelled)
            if process.poll() is not None:
                raise VideoEngineError("内蔵エンジンを起動できません。対応ドライバーと実行環境を確認してください。")
            if _listen_of(process, port):
                yield _LocalAPI(port, lambda: _listen_of(process, port))
                return
            time.sleep(.1)
        raise VideoEngineError("内蔵エンジンの起動確認に時間がかかりすぎました。")
    except (OSError, ValueError) as exc:
        raise VideoEngineError("MovieMakerの実行環境を起動できませんでした。") from exc
    finally:
        scope.close()
        if process is not None:
            with suppress(OSError, ProcessLookupError):
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            if drain is not None:
                drain.join(timeout=2)
            if process.stdout and (drain is None or done.is_set()):
                process.stdout.close()


def verify_changing_video(path, expected_frames, *, ffmpeg=None, expected_size=None,
                          expected_fps=None, extended_profile=False, require_audio=False):
    """Independent decoding prevents empty or repeated still frames from passing.

    This is an integrity check, not a semantic or visual quality score.
    """
    # The default remains unchanged. Explicit longer profiles still cap decode and
    # reject excess frames; a filename or stream cannot opt into this allowance.
    max_frames = 124 if extended_profile else 81
    if type(expected_frames) is not int or not 17 <= expected_frames <= max_frames:
        raise ValueError("検査用のフレーム数が範囲外です。")
    from .pipeline import find_ffmpeg
    check_profile = expected_size is not None or expected_fps is not None
    filters = "showinfo,scale=64:36" if check_profile else "scale=64:36"
    args = [ffmpeg or find_ffmpeg(), "-nostdin", "-v", "info",
            "-filter_threads", "1",
            "-i", str(path), "-map", "0:v:0", "-an", "-vf", filters,
            "-fps_mode", "passthrough", "-threads:v", "1", "-frames:v", str(expected_frames + 1),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    try:
        result = subprocess.run(args, capture_output=True, timeout=25,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoEngineError("生成された動画をデコードできません。") from exc
    size = 64 * 36 * 3
    if result.returncode != 0 or len(result.stdout) != expected_frames * size:
        raise VideoEngineError("生成された動画のフレーム数を確認できません。保存しません。")
    # Check the actual input, not the output rawvideo stream or the file suffix.
    header = result.stderr.split(b"Stream mapping:", 1)[0]
    container = re.search(rb"^Input #0, ([^\r\n]+), from ", header, re.M)
    brand = re.search(rb"^\s*major_brand\s*:\s*(\w+)\s*$", header, re.M)
    codec = re.search(rb"^\s*Stream #0:\d+[^\r\n]*?: Video:\s*(\w+)", header, re.M)
    if (not container or b"mp4" not in container[1].split(b",")
            or not brand or not re.fullmatch(rb"(?:isom|iso[2-9]|mp4[12]|avc1|dash)", brand[1])
            or not codec or codec[1] != b"h264"):
        raise VideoEngineError("生成結果がMP4/H.264ではありません。保存しません。")
    if check_profile:
        # showinfo sees decoded source frames before the thumbnail scale.
        records = [(float(ts), int(width), int(height)) for ts, width, height in re.findall(
            rb"Parsed_showinfo[^\n]*?\bpts_time:([-+0-9.eE]+)\s+[^\n]*?\bs:(\d+)x(\d+)",
            result.stderr)]
        if len(records) != expected_frames:
            raise VideoEngineError("生成された動画の寸法や再生速度を確認できません。保存しません。")
        if expected_size is not None and any((w, h) != expected_size for _, w, h in records):
            raise VideoEngineError("生成された動画のピクセル寸法が指定と異なります。保存しません。")
        if expected_fps is not None:
            start = records[0][0]
            # Account only for container time-base rounding, not dropped or repeated timestamps.
            if any(not math.isfinite(ts) or abs((ts - start) - i / expected_fps) > 0.001
                   for i, (ts, _, _) in enumerate(records)):
                raise VideoEngineError("生成された動画の再生速度が指定と異なります。保存しません。")
    sample = [result.stdout[i*size:(i+1)*size] for i in
              (0, expected_frames // 3, 2 * expected_frames // 3, expected_frames - 1)]
    changed = sum(sum(abs(a-b) for a, b in zip(first, second)) / size >= 1.5
                  for first, second in zip(sample, sample[1:]))
    if changed < 2:
        raise VideoEngineError("動画として十分なフレームの変化を確認できません。保存しません。")

    if require_audio:
        # Decode the first audio stream rather than trusting an MP4 track header.
        # Bound this inspection to the first second; silence is allowed by design.
        audio = [args[0], "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                 "-map", "0:a:0", "-vn", "-t", "1", "-ar", "8000", "-ac", "1",
                 "-f", "s16le", "pipe:1"]
        try:
            result = subprocess.run(audio, capture_output=True, timeout=25,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise VideoEngineError("生成された動画の音声をデコードできません。") from exc
        if result.returncode != 0 or len(result.stdout) < 4000:
            raise VideoEngineError("生成された動画の音声を確認できません。保存しません。")


def standalone_text_video(prompt, destination, *, local_app_data=None, cache=None,
                          cancelled=None, progress=None, cuda_uuid=None,
                          model_id=DEFAULT_BACKEND, **generation):
    """Provisioning done separately; never downloads, adopts a server or substitutes a demo."""
    from .video_backends import text_graph

    if model_id not in TEXT_BACKENDS:
        raise VideoEngineError(f"この動画モデルでは文章のみの入力に対応していません: {model_id}")
    backend = BACKENDS[model_id]
    graph = text_graph(model_id, prompt, **generation)
    options = {} if model_id == DEFAULT_BACKEND else {"manifest": backend}
    _standalone_video(graph, destination, local_app_data=local_app_data, cache=cache,
                      cancelled=cancelled, progress=progress, cuda_uuid=cuda_uuid, **options)


def standalone_image_video(prompt, source, destination, *, minimum=(192, 192),
                           local_app_data=None, cache=None, cancelled=None,
                           progress=None, cuda_uuid=None, model_id=DEFAULT_BACKEND, **generation):
    """Experimental explicit entry point for image-conditioned video."""
    from .i2v_probe import image_conditioning_plan

    if model_id not in IMAGE_BACKENDS:
        raise VideoEngineError(f"この動画モデルでは画像入力に対応していません: {model_id}")
    _check_cancel(cancelled)
    if model_id == MINIMAX_H3_LOCAL:
        from .minimax_h3_candidate import image_plan

        requested = tuple(generation.pop(name, value) for name, value in
                          (("frames", H3_FRAMES), ("fps", H3_FPS), ("steps", 20)))
        if requested != (H3_FRAMES, H3_FPS, 20) or generation.keys() - {"seed"}:
            raise ValueError("MiniMax H3の検証用動画設定を変更することはできません。")
        if not isinstance(minimum, (tuple, list)) or len(minimum) != 2 or any(
                type(value) is not int or value < 1 for value in minimum):
            raise ValueError("元絵のキャンバス寸法が無効です。")
        minimum = tuple(max(640, v) for v in minimum)
        condition, graph = image_plan(prompt, source, minimum=minimum, **generation)
    else:
        input_options = {} if model_id == DEFAULT_BACKEND else {"model_id": model_id}
        condition, graph = image_conditioning_plan(
            prompt, source, minimum=minimum, **input_options, **generation)
    options = {} if model_id == DEFAULT_BACKEND else {"manifest": BACKENDS[model_id]}
    _standalone_video(graph, destination, condition=condition, local_app_data=local_app_data,
                      cache=cache, cancelled=cancelled, progress=progress, cuda_uuid=cuda_uuid, **options)


def _stage_condition(api, session, condition, *, node="Wan22ImageToVideoLatent", port="start_image"):
    from .i2v_probe import CONDITION_FILE
    from .pngcodec import write_png

    try:
        write_png(str(session / "input" / CONDITION_FILE),
                  condition.width, condition.height, condition.data)
    except OSError as exc:
        raise VideoEngineError("専用フォルダーへ元絵を保存できません。") from exc
    try:
        spec = api.json("/object_info/LoadImage")["LoadImage"]["input"]["required"]["image"]
        options = spec[0]
    except (KeyError, IndexError, TypeError):
        options = None
    if not isinstance(options, list) or CONDITION_FILE not in options:
        raise VideoEngineError("内蔵エンジンで元絵を読み込めません。")
    try:
        optional = api.json("/object_info/" + node)[node]["input"]["optional"]
        start_image = optional[port]
    except (KeyError, TypeError):
        start_image = None
    if not isinstance(start_image, (list, tuple)) or not start_image or start_image[0] != "IMAGE":
        raise VideoEngineError("内蔵エンジンが元絵からの動画生成に対応していません。")


def _standalone_video(graph, destination, *, local_app_data, cache, cancelled,
                      progress, cuda_uuid, condition=None, manifest=None):
    import shutil
    import tempfile
    from functools import partial
    from .atomic_output import atomic_output, publish_new_file
    from .video_model_store import snapshot_root

    runtime = managed_runtime.runtime_directory(local_app_data)
    managed_runtime._verified_runtime(runtime)
    if progress:
        progress("モデルファイルを照合しています")
    try:
        files = verify_video_files(cache, cancel=cancelled, **({} if manifest is None else {"manifest": manifest}))
    except ModelDownloadCancelled as exc:
        raise VideoCancelled("動画生成を中止しました。") from exc
    if any(item.status != "verified" for item in files):
        raise VideoEngineError("必要な動画モデルが未取得、または照合できません。")
    _check_cancel(cancelled)
    h3 = manifest is MINIMAX_H3_MANIFEST
    engine_options = ({"runtime_config": partial(managed_runtime.start_plan,
                                                 model_layout="minimax-h3")} if h3 else {})
    # Only a per-run workspace; stale files elsewhere can never count as a result.
    with tempfile.TemporaryDirectory(prefix="moviemaker-ai-") as session:
        session = Path(session)
        if progress:
            progress("MovieMaker専用のエンジンを起動しています")
        with owned_engine(runtime_root=runtime, model_snapshot=snapshot_root(cache, **({} if manifest is None else {"manifest": manifest})),
                          session_root=session, cancelled=cancelled, cuda_uuid=cuda_uuid, **engine_options) as api:
            if condition is not None:
                _check_cancel(cancelled)
                image_node = graph["7"]["class_type"]
                if image_node == "Wan22ImageToVideoLatent":
                    _stage_condition(api, session, condition)
                elif h3:
                    _stage_condition(api, session, condition, node=image_node, port="first_frame")
                else:
                    _stage_condition(api, session, condition, node=image_node)
            video = request_video(api, session / "output", graph,
                                  cancelled=cancelled, progress=progress)
        if progress:
            progress("生成結果をデコードして確認しています")
        latent = graph["7"]["inputs"]
        verify_changing_video(video, latent["length"],
                              expected_size=(latent["width"], latent["height"]),
                              expected_fps=graph["10"]["inputs"]["fps"],
                              **({"extended_profile": True, "require_audio": True} if h3 else {}))
        _check_cancel(cancelled)
        def publish(source, target):
            _check_cancel(cancelled)
            (publish_new_file if condition is not None else os.replace)(source, target)
        atomic_output(destination, lambda tmp: shutil.copyfile(video, tmp),
                      suffix=".mp4", publish=publish)
