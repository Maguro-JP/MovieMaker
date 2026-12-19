@echo off
setlocal
set "ENVROOT=%LOCALAPPDATA%\MovieMaker\gpu-1.4"
set "PY=%ENVROOT%\Scripts\python.exe"
if exist "%ENVROOT%\ready" (
    del /f /q "%ENVROOT%\ready" >nul 2>&1
    if exist "%ENVROOT%\ready" goto marker_failed
)
where nvidia-smi >nul 2>&1 || goto failed
py -3.12 -m venv "%ENVROOT%" || goto failed
"%PY%" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || goto failed
"%PY%" -m pip install -r "%~dp0requirements-ai.txt" || goto failed
"%PY%" -c "import torch, onnxruntime, sentencepiece; from diffusers import LTXConditionPipeline, WanImageToVideoPipeline, LTXImageToVideoPipeline, WanVACEPipeline; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()" || goto failed
echo OK>"%ENVROOT%\ready" || goto failed
echo GPU setup complete. Open MovieMaker and select a video model in Chat.
pause
exit /b 0
:failed
echo Check the errors above. Requires Python 3.12 with py launcher and BF16 NVIDIA GPU with CUDA 12.8 driver support.
pause
exit /b 1

:marker_failed
echo Could not reset the previous GPU setup status. No setup changes were made.
pause
exit /b 1
