@echo off
REM Tests the included trained model on the 15 held-out scenarios, makes the
REM charts, runs the R analysis (if R is installed) and opens the live viewer.
cd /d "%~dp0"
call .venv\Scripts\activate
if not exist results mkdir results
copy /Y reference_model\neuroflow_v2_best.pth results\ >nul
copy /Y reference_model\neuroflow_v2_best_training_log.csv results\ >nul
python evaluate.py
python make_charts.py
where Rscript >nul 2>nul && Rscript r_analysis\neuroflow_analysis.R
python view_comparison.py
pause
