@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py %*
    goto :eof
)

if exist "..\v1\.venv\Scripts\python.exe" (
    "..\v1\.venv\Scripts\python.exe" main.py %*
    goto :eof
)

python main.py %*
