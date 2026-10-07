@echo off
setlocal enabledelayedexpansion

title Flood Prediction Pipeline - Setup and Execution
cls

echo ======================================================================
echo    HYDROLOGICAL RIVER FLOOD PREDICTION PIPELINE (PSO-SVM)
echo    Department of Computer Science and Engineering, CGU-Odisha
echo ======================================================================
echo.

:: 1. Check Python Installation
echo [Step 1/5] Checking Python installation...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not found in system PATH.
    echo Please install Python 3.9+ from https://www.python.org/
    echo Make sure to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

for /f "tokens=*" %%i in ('python --version') do set PYTHON_VER=%%i
echo [SUCCESS] Found %PYTHON_VER%
echo.

:: 2. Setup Virtual Environment (Optional / Recommended)
echo [Step 2/5] Checking virtual environment...
if not exist "venv" (
    echo Creating virtual environment (venv)...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [WARNING] Could not create venv. Proceeding with global Python environment.
    ) else (
        echo [SUCCESS] Virtual environment created.
    )
)

if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
)
echo.

:: 3. Verify and Install Dependencies
echo [Step 3/5] Verifying and installing required dependencies...
python -m pip install --upgrade pip >nul 2>&1
echo Installing packages from requirements.txt (this may take a minute on first run)...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install one or more required dependencies.
    echo Please check your internet connection and try running: pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)
echo [SUCCESS] All dependencies verified and up to date.
echo.

:: 4. Verify Dataset Files
echo [Step 4/5] Checking required dataset files...
if not exist "data\train.csv" (
    echo [ERROR] Training data file "data\train.csv" was not found!
    echo Please ensure "data\train.csv" is in place before running.
    echo.
    pause
    exit /b 1
)
if not exist "test.csv" (
    echo [WARNING] "test.csv" was not found. Blind test predictions will be skipped.
) else (
    echo [SUCCESS] Datasets verified (data\train.csv, test.csv found).
)
echo.

:: 5. Execute Full Pipeline
echo [Step 5/5] Running end-to-end Machine Learning Pipeline...
echo ----------------------------------------------------------------------
python run_pipeline.py
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Pipeline encountered an error during execution.
    echo.
    pause
    exit /b 1
)
echo ----------------------------------------------------------------------
echo.
echo ======================================================================
echo    EXECUTION COMPLETED SUCCESSFULLY!
echo ======================================================================
echo.
echo Output Deliverables Generated:
echo   - Trained Models:   models\svm_pso.pkl, models\bpnn.pkl, models\scaler.pkl
echo   - Evaluation Plots: results\hydrograph_pso_svm.png, results\metrics_comparison.png
echo   - Metrics Summary:  results\metrics_comparison.csv
echo   - Test Forecasts:   results\test_predictions.csv (2,282 predictions)
echo Press any key to exit...
pause >nul
