@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo لا توجد بيئة افتراضية في .venv
    echo انشئها بـ:  python -m venv .venv  ثم  .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo.
echo   صوت العميل - صندوق التنمية العقارية
echo   http://localhost:8502
echo.
echo   لإيقاف الواجهة: أغلق هذه النافذة أو اضغط Ctrl+C
echo.

start "" http://localhost:8502
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502 --server.headless true

pause
