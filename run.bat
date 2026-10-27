@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo .venv not found. Create it first:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo.
echo   Voice of Customer - http://localhost:8502
echo   Press Ctrl+C to stop.
echo.

start "" http://localhost:8502
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502 --server.headless true

pause
