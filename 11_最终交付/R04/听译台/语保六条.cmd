@echo off
cd /d "%~dp0"
python -X utf8 -B -c "import os;from six import DEST,restore,generate;p=DEST/'\u56de\u542c.html';p.exists() or (restore(),generate());os.startfile(p)"
if errorlevel 1 pause
