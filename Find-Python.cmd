@echo off
rem Sets PY312 to a Python 3.12 executable without asking the user to install Python.
rem Uses the py launcher when it has 3.12, otherwise fetches uv and a private Python 3.12.
set "PY312="
py -3.12 -c "" >nul 2>&1
if not errorlevel 1 (
  for /f "delims=" %%p in ('py -3.12 -c "import sys; print(sys.executable)"') do set "PY312=%%p"
  exit /b 0
)
set "UVDIR=%LOCALAPPDATA%\MovieMaker\uv"
if not exist "%UVDIR%\uv.exe" (
  echo Python 3.12 was not found. Downloading uv to install a private Python 3.12...
  if not exist "%UVDIR%" mkdir "%UVDIR%"
  curl.exe -fL -o "%UVDIR%\uv.zip" https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip || exit /b 1
  tar.exe -xf "%UVDIR%\uv.zip" -C "%UVDIR%" || exit /b 1
  del "%UVDIR%\uv.zip"
)
"%UVDIR%\uv.exe" python install 3.12 || exit /b 1
for /f "usebackq delims=" %%p in (`"%UVDIR%\uv.exe" python find --python-preference only-managed 3.12`) do set "PY312=%%p"
if not defined PY312 exit /b 1
exit /b 0
