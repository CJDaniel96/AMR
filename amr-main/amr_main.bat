@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
uv run --locked --no-dev python main.py
set "AMR_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %AMR_EXIT_CODE%
