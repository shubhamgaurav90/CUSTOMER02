@echo off
REM Customer Satisfaction Prediction - Quick Setup Script

echo.
echo ================================================================================
echo  Customer Satisfaction Prediction System - Setup Script
echo ================================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher from https://www.python.org
    pause
    exit /b 1
)

REM Install dependencies
echo[Step 1/3] Installing dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo [OK] Dependencies installed successfully
echo.

REM Run data cleaning
echo[Step 2/3] Running data cleaning and preprocessing...
python data_cleaning.py
if %errorlevel% neq 0 (
    echo ERROR: Data cleaning failed
    pause
    exit /b 1
)
echo [OK] Data cleaning completed successfully
echo.

REM Train model
echo[Step 3/3] Training machine learning model...
python train_model.py
if %errorlevel% neq 0 (
    echo ERROR: Model training failed
    pause
    exit /b 1
)
echo [OK] Model training completed successfully
echo.

REM Start Flask app
echo ================================================================================
echo  Setup Complete! Starting Flask Application...
echo ================================================================================
echo.
echo The application will be available at: http://localhost:5000
echo Press Ctrl+C to stop the server
echo.

python app.py

:end
pause
