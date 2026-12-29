@echo off
setlocal
chcp 65001 >nul
echo Starting AMR with AnomalyDINO support. Press Ctrl+C to stop.
call "%~dp0amr_main.bat" dino
set "AMR_EXIT_CODE=%ERRORLEVEL%"
if not "%AMR_EXIT_CODE%"=="0" pause
exit /b %AMR_EXIT_CODE%
