@echo off
cd /d "%~dp0"
echo Open http://127.0.0.1:5000 in your browser after Flask starts.
.venv\Scripts\python.exe app.py
pause
