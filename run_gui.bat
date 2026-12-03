@echo off
setlocal
if not exist ".venv\Scripts\python.exe" (
    echo First-time launch detected. Running setup_windows.bat...
    call setup_windows.bat
)
call .venv\Scripts\activate.bat
if not exist ".env" (
    copy .env.example .env >nul
)
echo Launching Smart Traffic AI Desktop GUI...
python gui_app.py
if %errorlevel% neq 0 pause
