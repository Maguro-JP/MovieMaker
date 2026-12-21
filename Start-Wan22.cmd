@echo off
setlocal
set MOVIEMAKER_VIDEO_MODE=wan22
cd /d "%~dp0"
set "MOVIEMAKER_AI_PYTHON=%CD%\.venv-wan22\Scripts\python.exe"
where nvidia-smi >nul 2>&1
if errorlevel 1 goto failed
if not exist "%MOVIEMAKER_AI_PYTHON%" (
  call "%~dp0Find-Python.cmd" || goto failed
  call "%%PY312%%" -m venv .venv-wan22
  if errorlevel 1 goto failed
)
"%MOVIEMAKER_AI_PYTHON%" -c "import torch, PySide6, imageio_ffmpeg, onnxruntime, sentencepiece; from diffusers import WanImageToVideoPipeline" >nul 2>&1
if errorlevel 1 (
  "%MOVIEMAKER_AI_PYTHON%" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  if errorlevel 1 goto failed
  "%MOVIEMAKER_AI_PYTHON%" -m pip install -r requirements-ai.txt PySide6 imageio-ffmpeg
  if errorlevel 1 goto failed
)
"%MOVIEMAKER_AI_PYTHON%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 1)"
if errorlevel 1 goto failed
if /i "%~1"=="test" (
  where ffprobe >nul 2>&1
  if errorlevel 1 goto missing
  where ffmpeg >nul 2>&1
  if errorlevel 1 goto missing
  "%MOVIEMAKER_AI_PYTHON%" -u -m tools.check_idle --engine wan22
) else (
  "%MOVIEMAKER_AI_PYTHON%" app_entry.py
)
if not errorlevel 1 exit /b 0
:failed
echo Check the log above, the internet connection, BF16 NVIDIA GPU and CUDA 12.8 driver support.
pause
exit /b 1
:missing
echo Install ffmpeg and ffprobe on PATH for the idle test.
pause
exit /b 1
