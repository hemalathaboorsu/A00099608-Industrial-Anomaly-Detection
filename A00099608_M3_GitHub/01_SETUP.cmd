@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv || py -3.12 -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
echo Setup completed. You can now use 02_START.cmd and 03_LAPTOP_REPORT.cmd.
pause
exit /b 0
:fail
echo Setup failed. Check Python 3.11 or 3.12 x64, the network and the error above.
pause
exit /b 1
