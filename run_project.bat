
@echo off
title Steel Defect Detection System

echo Starting Steel Defect Detection System...

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found.
    echo Please create .venv and install requirements first.
    pause
    exit /b 1
)

start "FastAPI Backend" cmd /k "call .venv\Scripts\activate.bat && python -m uvicorn backend.main:app --reload"

timeout /t 5 /nobreak >nul

start "Streamlit Frontend" cmd /k "call .venv\Scripts\activate.bat && python -m streamlit run frontend/app.py"

echo Application startup commands launched.
