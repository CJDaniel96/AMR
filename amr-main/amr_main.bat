@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "AMR_EXTRA="
if /i "%~1"=="dino" set "AMR_EXTRA=--extra dino"
uv run --locked --no-dev %AMR_EXTRA% python main.py
set "AMR_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %AMR_EXIT_CODE%
