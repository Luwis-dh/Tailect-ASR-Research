@echo off
setlocal
chcp 65001 >nul
set "page=%LOCALAPPDATA%\Tailect\R08\实测原声\换示范实验.html"
if exist "%page%" goto available
echo 此账户的换示范实验页尚未就绪，请查看 gridc 的方法和恢复说明。
if /I "%~1"=="--check" exit /b 1
pause
exit /b 1
:available
if /I "%~1"=="--check" exit /b 0
start "" "%page%"
exit /b %errorlevel%
