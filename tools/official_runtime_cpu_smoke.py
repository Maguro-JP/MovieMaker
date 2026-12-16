"""Opt-in Windows CPU smoke of pinned ComfyUI; never downloads model weights."""
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
from urllib.error import HTTPError

import psutil
from moviemaker import comfy_video as cv, managed_runtime as mr
from moviemaker import runtime_extractor as extractor, standalone_runtime_archive as archives
from moviemaker.pipeline import find_ffmpeg
from moviemaker.runtime_install import install_runtime


def main():
    if os.name != "nt" or "--allow-runtime-only-download" not in sys.argv:
        raise SystemExit("Windows only. Explicit --allow-runtime-only-download required (~2.05 GB plus unpacking).")
    print("Scope: Windows CPU engine/API/codec/process test only; no model download or inference.", flush=True)
    child_log = []
    ports = []
    with tempfile.TemporaryDirectory(prefix="moviemaker-official-runtime-") as td:
        home = Path(td).resolve()
        # Use isolated, ASCII-safe job ownership, with a working directory containing a space.
        base, models, session = [home / name for name in ("App Data", "empty-models", "session")]
        base.mkdir()
        models.mkdir()
        for leaf in ('diffusion_models', 'text_encoders', 'vae'):
            (models / 'split_files' / leaf).mkdir(parents=True)
        kwargs = dict(confirmed_asset_id=archives.ASSET_ID, local_app_data=base)
        milestone = [-1]
        def progress(done, total):
            next_mark = int(done * 10 // total)
            if next_mark > milestone[0]:
                milestone[0] = next_mark
                print(f"archive: {done}/{total}", flush=True)
        archives.download_runtime_archive(**kwargs, progress=progress)
        extractor.obtain(**kwargs)
        runtime = install_runtime(**kwargs)

        # Only test-specific override is --cpu. Production creates/binds/owns the child.
        def plan(**parameters):
            ports.append(parameters["port"])
            original = mr.start_plan(**parameters)
            return replace(original, arguments=(*original.arguments, "--cpu"))

        def capture(stream, ring, done):
            try:
                for chunk in iter(lambda: stream.readline(4096), b""):
                    ring.append(chunk)
                    child_log.append(chunk.decode("utf-8", "replace").rstrip())
                    del child_log[:-100]
            finally:
                done.set()

        # Three visually distinct frame batches; no model, image file, network, or hidden synthetic "AI".
        graph = {
            "1": {"class_type": "EmptyImage", "inputs":
                  {"width": 64, "height": 64, "batch_size": 6, "color": 0xFF0000}},
            "2": {"class_type": "EmptyImage", "inputs":
                  {"width": 64, "height": 64, "batch_size": 6, "color": 0x00FF00}},
            "3": {"class_type": "EmptyImage", "inputs":
                  {"width": 64, "height": 64, "batch_size": 6, "color": 0x0000FF}},
            "4": {"class_type": "ImageBatch", "inputs": {"image1": ["1", 0], "image2": ["2", 0]}},
            "5": {"class_type": "ImageBatch", "inputs": {"image1": ["4", 0], "image2": ["3", 0]}},
            "6": {"class_type": "CreateVideo", "inputs": {"images": ["5", 0], "fps": 8}},
            cv.OUTPUT_NODE: {"class_type": "SaveVideo", "inputs":
                {"video": ["6", 0], "filename_prefix": "MovieMaker/runtime-smoke",
                 "format": "mp4", "format.codec": "h264"}},
        }
        try:
            with patch.object(cv, "_drain", capture), cv.owned_engine(
                    runtime_root=runtime, model_snapshot=models, session_root=session,
                    runtime_config=plan, timeout=180) as api:
                for name in {node["class_type"] for node in graph.values()} | {"Wan22ImageToVideoLatent"}:
                    obj = api.json("/object_info/" + name)
                    if not isinstance(obj.get(name), dict):
                        raise RuntimeError(f"Missing built-in: {name}")
                fixture = api.json("/object_info/SaveVideo")["SaveVideo"]
                spec = fixture["input"]["required"]["format"]
                mp4 = cv._dynamic_combo_option(spec, "mp4")
                if not mp4 or not cv._dynamic_combo_option(mp4["inputs"]["required"]["codec"], "h264"):
                    raise RuntimeError("Pinned container/codec schema mismatch")
                stats = api.json("/system_stats")
                if stats["system"]["comfyui_version"].lstrip("v") != mr.RELEASE.lstrip("v"):
                    raise RuntimeError(f"Unexpected runtime version: {stats['system']['comfyui_version']}")
                if not stats["system"]["embedded_python"]:
                    raise RuntimeError("The process did not use embedded Python")
                result = api.json("/prompt", {"prompt": graph})
                prompt_id = result.get("prompt_id", "")
                if not re.fullmatch(r"[0-9a-fA-F-]{1,64}", prompt_id):
                    raise RuntimeError(f"Worker rejected prompt: {result!r}")
                deadline = time.monotonic() + 90
                output = None
                while time.monotonic() < deadline:
                    history = api.json("/history/" + prompt_id)
                    try:
                        output = cv._result_path(history, prompt_id, session / "output")
                    except cv.VideoEngineError:
                        print(json.dumps(history, ensure_ascii=True)[:12000], file=sys.stderr)
                        raise
                    if output is not None:
                        break
                    time.sleep(.25)
                if output is None:
                    raise TimeoutError("Worker did not publish owned MP4")
                # Independent, actual raw RGB decode verifies 18 frames and transitions.
                cv.verify_changing_video(output, 18, ffmpeg=find_ffmpeg())
                check = subprocess.run([find_ffmpeg(), "-nostdin", "-i", str(output),
                                        "-map", "0:v:0", "-frames:v", "18", "-f", "null", "-"],
                                       capture_output=True, text=True, errors="replace", timeout=30)
                if check.returncode or not re.search(r"Video:\s+h264.*64x64", check.stderr):
                    raise RuntimeError(f"Expected actual 64x64 H.264 MP4:\n{check.stderr}")
            # Confirm connection closed after owned Job scope; don't connect to or adopt another instance.
            for port in ports:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.settimeout(.5)
                    if sock.connect_ex(("127.0.0.1", port)) == 0:
                        raise RuntimeError("Worker socket still open after Job close")
        except Exception as exc:
            cause = exc.__cause__
            while cause is not None:
                if isinstance(cause, HTTPError):
                    print(cause.read(32768).decode("utf-8", "replace"), file=sys.stderr)
                    break
                cause = cause.__cause__
            print("Bounded vendor output:\n" + "\n".join(child_log), file=sys.stderr)
            raise
    print(f"Windows CPU runtime/codec/owner smoke OK; psutil {psutil.__version__}; NO model inference.")


if __name__ == "__main__":
    main()
