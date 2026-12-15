@echo off
cd /d "%~dp0"
python -X utf8 -B compare.py --teach
if errorlevel 1 pause
