@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
if not exist .venv\Scripts\python.exe (
  py -3.11 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt || goto fail
"%PY%" -m pip check || goto fail
"%PY%" -m unittest discover -s tests -v || goto fail
echo Running ForestGuard. See run.log for progress.
"%PY%" run.py > run.log 2>&1 || goto fail
echo Results saved to ForestGuard-results.zip
"%PY%" -m streamlit run app.py --server.address localhost || goto fail
exit /b 0
:fail
echo Execution stopped. Check the console and run.log if present.
pause
exit /b 1
