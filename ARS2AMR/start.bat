@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
pushd "%~dp0" || exit /b 1
where uv >nul 2>nul
if errorlevel 1 (
    echo uv was not found. Install uv and reopen this launcher.
    pause
    popd
    exit /b 2
)
echo Starting ARS2AMR. Press Ctrl+C to stop.
uv run --locked --no-dev python ARS2AMR.py %*
set "ARS_EXIT_CODE=%ERRORLEVEL%"
if not "%ARS_EXIT_CODE%"=="0" pause
popd
exit /b %ARS_EXIT_CODE%
