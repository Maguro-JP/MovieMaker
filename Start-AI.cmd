@echo off
cd /d "%~dp0"
if not exist ".venv-ai\Lib\site-packages\pyopenjtalk\__init__.py" (
  py -3.12 setup_ai.py
  if errorlevel 1 goto failed
)
".venv-ai\Scripts\python.exe" app_entry.py
if not errorlevel 1 exit /b 0
:failed
echo Install Python 3.12 and run py -3.12 setup_ai.py to repair the AI environment.
pause
exit /b 1
