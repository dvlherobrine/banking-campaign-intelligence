@echo off
title Banking Campaign Public Website Launcher (Node.js + ngrok)
cd /d "%~dp0"

echo ========================================================
echo   Launching BankPropensity AI Public Website (Node.js + ngrok)
echo ========================================================

where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js is not installed or not in PATH!
    pause
    exit /b 1
)

if not exist "backend_node\node_modules" (
    echo [INFO] Installing Node.js dependencies...
    call npm --prefix backend_node install
    if errorlevel 1 (
        echo [ERROR] npm install failed!
        pause
        exit /b 1
    )
)

echo [INFO] Starting Node.js + ONNX server on http://127.0.0.1:8000 ...
start "BankPropensity Server (Node.js)" /min cmd /c "node backend_node\server.js"

echo [INFO] Waiting 3 seconds for server to boot...
timeout /t 3 /nobreak >nul

echo [INFO] Launching ngrok tunnel on port 8000...
echo [INFO] Copy your public https://....ngrok-free.dev link from the ngrok window below.
ngrok http 8000
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to launch ngrok. Make sure ngrok is installed and authenticated.
    pause
)
