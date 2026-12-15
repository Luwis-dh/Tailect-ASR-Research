@echo off
cd /d "%~dp0"
python -X utf8 -B listen.py %*
if errorlevel 1 pause
