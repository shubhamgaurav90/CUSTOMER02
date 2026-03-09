#!/bin/bash
# Customer Satisfaction Prediction - Quick Setup Script

echo ""
echo "================================================================================"
echo " Customer Satisfaction Prediction System - Setup Script"
echo "================================================================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed or not in PATH"
    echo "Please install Python 3.8 or higher from https://www.python.org"
    exit 1
fi

# Install dependencies
echo "[Step 1/3] Installing dependencies..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies"
    exit 1
fi
echo "[OK] Dependencies installed successfully"
echo ""

# Run data cleaning
echo "[Step 2/3] Running data cleaning and preprocessing..."
python3 data_cleaning.py
if [ $? -ne 0 ]; then
    echo "ERROR: Data cleaning failed"
    exit 1
fi
echo "[OK] Data cleaning completed successfully"
echo ""

# Train model
echo "[Step 3/3] Training machine learning model..."
python3 train_model.py
if [ $? -ne 0 ]; then
    echo "ERROR: Model training failed"
    exit 1
fi
echo "[OK] Model training completed successfully"
echo ""

# Start Flask app
echo "================================================================================"
echo " Setup Complete! Starting Flask Application..."
echo "================================================================================"
echo ""
echo "The application will be available at: http://localhost:5000"
echo "Press Ctrl+C to stop the server"
echo ""

python3 app.py
