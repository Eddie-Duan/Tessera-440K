@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\serial_term.ps1"
echo.
echo === closed, press any key ===
pause >nul
