@echo off
setlocal DisableDelayedExpansion
set "aeg_python=%~dp0.venv-windows\Scripts\python.exe"
if not exist "%aeg_python%" (
    echo Run "Set up AEGLab.cmd" in this folder first.
    if "%~1"=="" pause
    exit /b 1
)
"%aeg_python%" "%~dp0aeg_tk.py" %*
set "app_status=%errorlevel%"
if not "%app_status%"=="0" if "%~1"=="" pause
exit /b %app_status%
