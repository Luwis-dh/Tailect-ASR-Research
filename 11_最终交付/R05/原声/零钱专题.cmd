@echo off
cd /d "%~dp0"
python -X utf8 -B -c "from render_cash import build; import os; os.startfile(build())"
if errorlevel 1 pause
