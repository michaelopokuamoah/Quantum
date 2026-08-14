@echo off
cd /d "%~dp0"
echo Installing QGIF automatic training dependencies...
python -m pip install -r requirements-training.txt
if errorlevel 1 (
  echo.
  echo Installation failed. Check that Python is installed and available as "python".
  pause
  exit /b 1
)
echo.
echo Training dependencies installed successfully.
pause
