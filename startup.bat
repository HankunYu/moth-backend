@echo off
setlocal enabledelayedexpansion

echo ===========================================
echo           Moth System Startup
echo ===========================================
echo.

:: Step 1: Update IP configurations
echo [1/3] Updating IP configurations...
call check_ip.bat
if errorlevel 1 (
    echo Failed to update IP configurations
    exit /b 1
)

echo IP configurations updated successfully!
echo Waiting 1 second before starting Unity game...
timeout /t 1 /nobreak >nul

:: Step 2: Start Unity game

echo [2/3] Starting Unity game...
set "UNITY_EXE_PATH=C:\Users\DY\Desktop\Build\Moth.exe"
echo Starting Unity game at: !UNITY_EXE_PATH!
if exist "!UNITY_EXE_PATH!" (
    start "" "!UNITY_EXE_PATH!"
    echo Unity game started successfully
) else (
    echo ERROR: Unity executable not found at !UNITY_EXE_PATH!
    echo Please update the UNITY_EXE_PATH in this script
    exit /b 1
)

echo Waiting 2 seconds before starting Python controller...
timeout /t 2 /nobreak >nul

:: Step 3: Start Python controller in WSL
@echo off
wsl zsh -c "cd /mnt/c/Users/DY/Desktop/moth-backend && source venv1/bin/activate && python3 moth_controller.py"
pause	