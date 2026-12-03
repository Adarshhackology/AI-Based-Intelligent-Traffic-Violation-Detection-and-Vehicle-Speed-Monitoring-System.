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
echo Launching Smart Traffic AI Streamlit GUI at http://localhost:8501 ...
start "" http://localhost:8501
python -m streamlit run app.py --server.port 8501
pause
