@echo off
setlocal DisableDelayedExpansion
where py.exe >nul 2>nul
if errorlevel 1 (
    echo Install 64-bit Python 3.12 for Windows with the py launcher and Tcl/Tk.
    echo If Python 3.12 is already on PATH, run python windows_setup.py cuda or cpu from GNN.
    if "%~1"=="" pause
    exit /b 1
)
py -3.12 "%~dp0windows_setup.py" %*
set "setup_status=%errorlevel%"
if "%~1"=="" pause
exit /b %setup_status%
