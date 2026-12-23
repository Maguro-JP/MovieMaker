@echo off
rem For developers: builds only the GPU environment, without the app.
rem The Start menu entry opens the same setup as the app (MovieMaker.exe --ai-setup).
setlocal
set "ENVROOT=%LOCALAPPDATA%\MovieMaker\gpu-1.4"
set "PY=%ENVROOT%\Scripts\python.exe"
rem A failed or interrupted re-run must not leave the previous ready marker.
if exist "%ENVROOT%\ready" del "%ENVROOT%\ready"
where nvidia-smi >nul 2>&1 || goto no_gpu
rem Python 3.12 is not required beforehand. Use the py launcher when it has 3.12,
rem otherwise fetch uv (a single exe) and let it download a private Python 3.12.
py -3.12 -c "" >nul 2>&1 && goto with_py
set "UVDIR=%LOCALAPPDATA%\MovieMaker\uv"
if exist "%UVDIR%\uv.exe" goto with_uv
echo Python 3.12 was not found. Downloading uv to install a private Python 3.12...
if not exist "%UVDIR%" mkdir "%UVDIR%" || goto failed
curl.exe -fL -o "%UVDIR%\uv.zip" https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip || goto failed
tar.exe -xf "%UVDIR%\uv.zip" -C "%UVDIR%" || goto failed
del "%UVDIR%\uv.zip"
:with_uv
"%UVDIR%\uv.exe" venv --seed --python 3.12 --python-preference only-managed --allow-existing "%ENVROOT%" || goto failed
goto venv_ready
:with_py
py -3.12 -m venv "%ENVROOT%" || goto failed
:venv_ready
"%PY%" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || goto failed
"%PY%" -m pip install -r "%~dp0requirements-ai.txt" || goto failed
"%PY%" -c "import torch, onnxruntime, sentencepiece; from diffusers import LTXConditionPipeline, WanImageToVideoPipeline, LTXImageToVideoPipeline, WanVACEPipeline; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); x = torch.ones(8, 8, device='cuda', dtype=torch.bfloat16); assert float((x @ x).sum()) == 512.0" || goto failed
echo OK>"%ENVROOT%\ready"
echo GPU setup complete. Open MovieMaker and select a video model in Chat.
pause
exit /b 0
:no_gpu
echo No NVIDIA GPU was found: nvidia-smi is missing. This script sets up the GPU environment only.
echo On a PC without an NVIDIA GPU, open MovieMaker and use the first item of the Help menu.
echo Its first button sets up a CPU environment instead: idle motion, AI drawing and chat work there.
pause
exit /b 1
:failed
echo Check the errors above. Requires an internet connection and a BF16 NVIDIA GPU with CUDA 12.8 driver support.
pause
exit /b 1
