@echo off
REM One-time setup for the 2x2 course project (Windows). Needs Python 3.10-3.12.
cd /d "%~dp0"
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup finished. Next: 2_run_demo_windows.bat (uses the included trained model)
echo or 3_train_your_own_windows.bat (trains your own model, 25-45 minutes).
pause
