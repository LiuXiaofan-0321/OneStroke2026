@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if defined ONESTROKE_PYTHON (
    "%ONESTROKE_PYTHON%" -u launch.py %*
    goto finish
)
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" (
    "%CONDA_PREFIX%\python.exe" -u launch.py %*
    goto finish
)
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    "%VIRTUAL_ENV%\Scripts\python.exe" -u launch.py %*
    goto finish
)
where py.exe >nul 2>&1
if not errorlevel 1 (
    py -3 -u launch.py %*
    goto finish
)
for %%P in ("%USERPROFILE%\miniconda3\python.exe" "%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniforge3\python.exe") do if exist "%%~P" (
    "%%~P" -u launch.py %*
    goto finish
)
python -u launch.py %*
:finish
set "rc=%ERRORLEVEL%"
if not "%rc%"=="0" echo Job incomplete. See logs or set ONESTROKE_PYTHON to your existing CUDA python.exe.
if "%~1"=="" pause
popd
exit /b %rc%
