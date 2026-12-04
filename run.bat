@echo off
title Banking Campaign Intelligence Server (Node.js)
cd /d "%~dp0"

echo ========================================================
echo   Starting Banking Campaign Intelligence API ^& UI (Node.js)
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

echo [INFO] Waiting 3 seconds for server to initialize...
timeout /t 3 /nobreak >nul

echo [INFO] Opening UI in default browser: http://127.0.0.1:8000/ui/
start "" http://127.0.0.1:8000/ui/
