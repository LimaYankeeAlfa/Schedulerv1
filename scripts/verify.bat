@echo off
setlocal

for %%I in ("%~dp0..") do set "REPO_ROOT=%%~fI"
set "PYTHON_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo ERROR: Virtual environment Python not found at "%PYTHON_EXE%". >&2
    exit /b 1
)

if defined PYTHONPATH (
    set "PYTHONPATH=%REPO_ROOT%;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%REPO_ROOT%"
)

cd /d "%REPO_ROOT%"
"%PYTHON_EXE%" scripts\check_repo_invariants.py
if errorlevel 1 exit /b %ERRORLEVEL%
"%PYTHON_EXE%" -m pytest -q
exit /b %ERRORLEVEL%
