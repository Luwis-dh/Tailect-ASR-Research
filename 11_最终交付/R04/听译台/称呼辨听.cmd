@echo off
cd /d "%~dp0"
python -X utf8 -B kin.py
if errorlevel 1 pause
