@echo off
setlocal
chcp 65001 >nul
set "page=%LOCALAPPDATA%\Tailect\R08\实测原声\近音听辨.html"
if exist "%page%" goto available
echo 缺少本账户的近音听辨页。请查看同目录的复算.md 恢复说明。
if /I "%~1"=="--check" exit /b 1
pause
exit /b 1
:available
if /I "%~1"=="--check" exit /b 0
start "" "%page%"
exit /b %errorlevel%
