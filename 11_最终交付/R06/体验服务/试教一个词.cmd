@echo off
cd /d "%~dp0"
python -X utf8 -B teach_one.py
if errorlevel 1 pause
