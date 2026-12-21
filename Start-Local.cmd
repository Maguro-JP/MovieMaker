@echo off
setlocal
cd /d "%~dp0"
set "MOVIEMAKER_AI_PYTHON=%CD%\.venv-local\Scripts\python.exe"
if not exist "%MOVIEMAKER_AI_PYTHON%" (
  call "%~dp0Find-Python.cmd" || goto failed
  call "%%PY312%%" -m venv .venv-local
  if errorlevel 1 goto failed
)
"%MOVIEMAKER_AI_PYTHON%" -c "import PySide6, imageio_ffmpeg, numpy, PIL, onnxruntime, huggingface_hub" >nul 2>&1
if errorlevel 1 (
  "%MOVIEMAKER_AI_PYTHON%" -m pip install PySide6 imageio-ffmpeg numpy Pillow onnxruntime huggingface_hub
  if errorlevel 1 goto failed
)
if /i "%~1"=="chat" (
  "%MOVIEMAKER_AI_PYTHON%" -c "import torch, transformers" >nul 2>&1
  if errorlevel 1 (
    "%MOVIEMAKER_AI_PYTHON%" -m pip install "torch>=2.6,<3" transformers==4.56.2 "huggingface-hub>=0.34,<1"
    if errorlevel 1 goto failed
  )
)
if /i "%~1"=="test" (
  "%MOVIEMAKER_AI_PYTHON%" -u -m tools.check_idle --engine breeze
) else (
  "%MOVIEMAKER_AI_PYTHON%" app_entry.py
)
if not errorlevel 1 exit /b 0
:failed
echo Check the setup log above and the internet connection.
pause
exit /b 1
