@echo off
setlocal enabledelayedexpansion

echo ===========================================
echo           Moth System Startup
echo ===========================================
echo.

:: Step 1: Update IP configurations
@REM echo [1/3] Updating IP configurations...
@REM call check_ip.bat
@REM if errorlevel 1 (
@REM     echo Failed to update IP configurations
@REM     exit /b 1
@REM )

@REM echo IP configurations updated successfully!
@REM echo Waiting 1 second before starting Unity game...
@REM timeout /t 1 /nobreak >nul

:: Step 2: Start Unity game

echo [2/4] Starting Unity game...
set "UNITY_EXE_PATH=C:\/Users/Administrator/Desktop\Moth\Moth.exe"
echo Starting Unity game at: !UNITY_EXE_PATH!
if exist "!UNITY_EXE_PATH!" (
    start "" "!UNITY_EXE_PATH!"
    echo Unity game started successfully
) else (
    echo ERROR: Unity executable not found at !UNITY_EXE_PATH!
    echo Please update the UNITY_EXE_PATH in this script
    exit /b 1
)

echo Waiting 2 seconds before warming up Ollama...
timeout /t 2 /nobreak >nul

:: Step 3: Pre-warm Ollama model to avoid cold-start timeouts
echo [3/4] Pre-warming Ollama model...
wsl bash -lc "curl -s -X POST -H 'Content-Type: application/json' -d '{\"model\":\"deepseek-r1:1.5b\",\"prompt\":\"warmup\",\"stream\":false}' http://127.0.0.1:11434/api/generate > /dev/null"
if errorlevel 1 (
    echo WARNING: Ollama warmup request failed or timed out. Continuing startup...
) else (
    echo Ollama warmup completed successfully.
)

:: Step 4: Start Python controller in WSL
@echo off
wsl bash -c "cd /mnt/c/Users/Administrator/Desktop/moth-backend && python3 moth_controller.py"
pause	
