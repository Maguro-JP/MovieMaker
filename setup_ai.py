"""Prepare a private, CPU-only Python environment for the SD-Turbo desktop workflow."""
from pathlib import Path
import os
import subprocess
import sys
import venv


def main():
    root = Path(__file__).resolve().parent
    env = root / ".venv-ai"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.create(env, with_pip=True)
    pip = [str(python), "-m", "pip", "install"]
    if sys.platform != "darwin":
        subprocess.run([*pip, "torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run([*pip, "-r", str(root / "requirements-ai.txt"), "PySide6", "imageio-ffmpeg"], check=True)
    subprocess.run([str(python), "-c", "import torch, onnxruntime, sentencepiece, pyopenjtalk; from diffusers import StableDiffusionPipeline"], check=True)
    print("AI の準備ができました。初回生成時にモデルをダウンロードします。")
    if "--launch" in sys.argv:
        subprocess.run([str(python), str(root / "app_entry.py")], check=True)


if __name__ == "__main__":
    main()
