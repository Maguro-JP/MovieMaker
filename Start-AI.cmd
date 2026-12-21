@echo off
cd /d "%~dp0"
if not exist ".venv-ai\Lib\site-packages\pyopenjtalk\__init__.py" (
  call "%~dp0Find-Python.cmd" || goto failed
  call "%%PY312%%" setup_ai.py
  if errorlevel 1 goto failed
)
".venv-ai\Scripts\python.exe" app_entry.py
if not errorlevel 1 exit /b 0
:failed
echo Check the log above and the internet connection, then run Start-AI.cmd again.
pause
exit /b 1
