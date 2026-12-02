@echo off
setlocal
cd /d "%~dp0"
if not exist "runtime\python.exe" (echo Please extract the entire ZIP first. & pause & exit /b 1)
"runtime\python.exe" -B -m anomaly_demo.share_launcher --open
if errorlevel 1 pause
