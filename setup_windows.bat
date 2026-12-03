@echo off
setlocal enabledelayedexpansion
echo ============================================================
echo  Smart Traffic AI - Local Windows Setup (GTX 1650 / CPU)
echo ============================================================

set PYTHON_CMD=
py -3.11 --version >nul 2>&1 && set PYTHON_CMD=py -3.11
if "%PYTHON_CMD%"=="" (
    py -3.12 --version >nul 2>&1 && set PYTHON_CMD=py -3.12
)
if "%PYTHON_CMD%"=="" (
    py -3.10 --version >nul 2>&1 && set PYTHON_CMD=py -3.10
)
if "%PYTHON_CMD%"=="" (
    python --version >nul 2>&1 && set PYTHON_CMD=python
)

if "%PYTHON_CMD%"=="" (
    echo [ERROR] Python 3.10-3.12 was not found on PATH. Install Python 3.11 or 3.12 first.
    pause
    exit /b 1
)

echo Using Python: %PYTHON_CMD%
if not exist ".venv" (
    echo Creating virtual environment in .venv ...
    %PYTHON_CMD% -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo.
echo Checking for NVIDIA GPU (nvidia-smi)...
nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo NVIDIA GPU detected. Installing CUDA-enabled PyTorch (cu124)...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
) else (
    echo No NVIDIA GPU detected via nvidia-smi. Installing default/CPU dependencies...
)

echo.
echo Installing Smart Traffic AI dependencies...
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements-cpu.txt
echo.
echo Optional: installing PaddleOCR (if this fails on your Python version, the app still runs with OCR disabled):
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org "paddlepaddle>=2.6.2,<3.1.0" "paddleocr>=2.7.3,<3.0.0" "opencv-python>=4.9.0,<4.12.0" || echo [WARN] PaddleOCR installation skipped or failed; ANPR OCR will run in fallback mode.

if not exist ".env" (
    copy .env.example .env >nul
    echo Created .env from .env.example (DRY_RUN=true by default).
)

echo.
echo Running system diagnostics...
python diagnose.py
echo.
echo Setup finished. Use run_gui.bat for the Desktop GUI or run_app.bat for the Streamlit Dashboard.
exit /b 0
