@echo off
setlocal DisableDelayedExpansion
set "aeg_python=%~dp0.venv-windows\Scripts\python.exe"
if not exist "%aeg_python%" (
    echo Run "Set up AEGLab.cmd" in this folder first.
    if "%~1"=="" pause
    exit /b 1
)
pushd "%~dp0.." || exit /b 1
set "GNN_ENABLE_CASE_UPLOAD=1"
"%aeg_python%" -m streamlit run "GNN\app_streamlit_gnn_powergrid.py" --server.address=127.0.0.1 --server.headless=false --server.fileWatcherType=none --browser.gatherUsageStats=false
set "app_status=%errorlevel%"
popd
if not "%app_status%"=="0" pause
exit /b %app_status%
