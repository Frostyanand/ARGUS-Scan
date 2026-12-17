@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"
echo ============================================================
echo   ARGUS-Scan Workstation Setup
echo ============================================================
echo.

REM 1. Locate Python 3.10+
set "SYS_PY="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
    if !errorlevel!==0 set "SYS_PY=py -3"
)
if not defined SYS_PY (
    where python >nul 2>&1
    if %errorlevel%==0 (
        python -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
        if !errorlevel!==0 set "SYS_PY=python"
    )
)
if not defined SYS_PY (
    echo [ERROR] Python 3.10 or newer is required. Install Python 3.10+ and re-run setup.bat.
    pause
    exit /b 1
)

REM 2. Select existing dr\.venv_gpu or create .venv
set "VENV_PY="
if exist "dr\.venv_gpu\Scripts\python.exe" (
    set "VENV_PY=dr\.venv_gpu\Scripts\python.exe"
    echo [1/5] Using existing virtual environment: dr\.venv_gpu
) else (
    if not exist ".venv\Scripts\python.exe" (
        echo [1/5] Creating virtual environment in .venv ...
        %SYS_PY% -m venv .venv
        if !errorlevel! neq 0 (
            echo [ERROR] Failed to create Python virtual environment.
            pause
            exit /b 1
        )
    ) else (
        echo [1/5] Using existing virtual environment: .venv
    )
    set "VENV_PY=.venv\Scripts\python.exe"
)

echo [2/5] Upgrading pip and checking PyTorch runtime...
"%VENV_PY%" -m pip install --upgrade pip
if %errorlevel% neq 0 (
    echo [ERROR] pip upgrade failed.
    pause
    exit /b 1
)

"%VENV_PY%" -c "import torch, torchvision" >nul 2>&1
if %errorlevel% neq 0 (
    where nvidia-smi >nul 2>&1
    if !errorlevel!==0 (
        echo [2/5] NVIDIA GPU detected. Installing CUDA-enabled PyTorch...
        "%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
        if !errorlevel! neq 0 (
            echo [WARN] CUDA wheel index failed; falling back to default PyPI PyTorch...
            "%VENV_PY%" -m pip install torch torchvision
        )
    ) else (
        echo [2/5] No NVIDIA GPU detected. Installing CPU PyTorch...
        "%VENV_PY%" -m pip install torch torchvision
    )
) else (
    echo [2/5] PyTorch already installed.
)

echo [3/5] Installing runtime dependencies...
"%VENV_PY%" -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install requirements.txt.
    pause
    exit /b 1
)

echo [4/5] Verifying / downloading model checkpoints...
"%VENV_PY%" scripts\download_models.py
set "DL_EXIT=%errorlevel%"
if %DL_EXIT%==2 (
    echo.
    echo [NOTE] Google Drive model archive URL is not yet configured in scripts\download_models.py.
    echo        Environment dependencies and launcher will still be finalized.
) else if %DL_EXIT% neq 0 (
    echo [ERROR] Model download or verification failed.
    pause
    exit /b 1
)

echo [5/5] Building ARGUS-Scan.exe launcher and checking web bundle...
set "CSC_EXE=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if exist "%CSC_EXE%" (
    "%CSC_EXE%" /nologo /optimize /out:"ARGUS-Scan.exe" "launcher\ARGUS-Scan.cs"
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to compile ARGUS-Scan.exe.
        pause
        exit /b 1
    )
) else (
    echo [WARN] .NET Framework csc.exe not found; using pre-built ARGUS-Scan.exe if present.
)

if not exist "web\dist\index.html" (
    where npm >nul 2>&1
    if !errorlevel!==0 (
        echo Building frontend bundle...
        pushd web
        call npm install
        call npm run build
        popd
    ) else (
        echo [WARN] web\dist\index.html missing and npm not found.
    )
)

echo.
echo ============================================================
if %DL_EXIT%==2 (
    echo   Setup finished (pending model archive URL).
    echo   Once models are placed in dr\outputs\models\, launch ARGUS-Scan.exe.
) else (
    echo   ARGUS-Scan setup complete.
    echo   Double-click ARGUS-Scan.exe to start screening.
)
echo ============================================================
pause
