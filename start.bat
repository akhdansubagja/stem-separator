@echo off
chcp 65001 >nul
title StemLab — Local Audio Stem Separator
cd /d "%~dp0"

echo ================================================================
echo   StemLab — Local Audio Stem Separator (Windows)
echo ================================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python tidak ditemukan di PATH.
    echo         Silakan instal Python 3.11-3.13 dari https://www.python.org/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [SETUP] Menjalankan setup otomatis sesuai hardware perangkat ini...
    python setup.py
    if errorlevel 1 (
        echo [ERROR] Setup gagal. Periksa koneksi internet dan ulangi.
        pause
        exit /b 1
    )
)

rem Pastikan cache model tersimpan di dalam folder proyek ini
set "TORCH_HOME=%~dp0models\torch"
set "HF_HOME=%~dp0models\huggingface"
set "HUGGINGFACE_HUB_CACHE=%~dp0models\huggingface\hub"
set "HF_HUB_DISABLE_XET=1"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

echo [START] Menjalankan server di http://localhost:8000 ...
echo         Browser akan terbuka otomatis dalam beberapa detik.
echo         Tekan Ctrl+C untuk menghentikan server.
echo.

start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8000"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

pause
