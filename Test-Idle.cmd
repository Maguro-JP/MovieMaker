@echo off
cd /d "%~dp0"
call Start-Local.cmd test
if errorlevel 1 exit /b 1
start "" "%CD%\review"
