@echo off
setlocal
set "ENVROOT=%LOCALAPPDATA%\MovieMaker\gpu-1.4"
set "PY=%ENVROOT%\Scripts\python.exe"
rem A failed or interrupted re-run must not leave the previous ready marker.
if exist "%ENVROOT%\ready" del "%ENVROOT%\ready"
where nvidia-smi >nul 2>&1 || goto failed
py -3.12 -m venv "%ENVROOT%" || goto failed
"%PY%" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || goto failed
"%PY%" -m pip install -r "%~dp0requirements-ai.txt" || goto failed
"%PY%" -c "import torch, onnxruntime, sentencepiece; from diffusers import LTXConditionPipeline, WanImageToVideoPipeline, LTXImageToVideoPipeline, WanVACEPipeline; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()" || goto failed
echo OK>"%ENVROOT%\ready"
echo GPU setup complete. Open MovieMaker and select a video model in Chat.
pause
exit /b 0
:failed
echo Check the errors above. Requires Python 3.12 with py launcher and BF16 NVIDIA GPU with CUDA 12.8 driver support.
pause
exit /b 1
