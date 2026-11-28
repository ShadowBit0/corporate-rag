@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start-windows.ps1" %*
if errorlevel 1 (
    echo Startup failed. See the message above and data\launcher-llm.log if present.
    if "%~1"=="" pause
    exit /b 1
)
