@echo off
REM Trains your own NeuroFlow model, tests it and makes all charts (25-45 min).
cd /d "%~dp0"
call .venv\Scripts\activate
python run_all.py
where Rscript >nul 2>nul && Rscript r_analysis\neuroflow_analysis.R
pause
