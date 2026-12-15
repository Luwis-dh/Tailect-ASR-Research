@echo off
setlocal
cd /d "%~dp0"
python -B -X utf8 hear_gloss.py
if errorlevel 1 pause
