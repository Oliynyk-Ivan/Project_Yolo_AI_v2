@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python 3.10 or newer was not found. Install Python and select "Add Python to PATH".
    pause
    exit /b 1
)

python -m venv .venv
if errorlevel 1 goto failed
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto failed
python -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo.
echo Installation completed. Start the program with run_windows.bat.
pause
exit /b 0

:failed
echo.
echo Installation failed. Review the error message above.
pause
exit /b 1

