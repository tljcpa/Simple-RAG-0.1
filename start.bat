@echo off
setlocal

:: Path to Python 3.10 (Based on your logs)
set PYTHON_EXE=C:\Users\zdwkt\AppData\Local\Programs\Python\Python310\python.exe

if not exist .env (
    echo [ERROR] .env file not found!
    pause
    exit /b
)

set PYTHONPATH=%PYTHONPATH%;%cd%

echo [INFO] Starting Simple-RAG...
echo [INFO] Using: %PYTHON_EXE%
echo -------------------------------------------------------

"%PYTHON_EXE%" -m app.main

pause