@echo off
setlocal

rem Launch the MusicXML split JSON editor with the project's Python environment.
set "PROJECT_DIR=%~dp0"
set "VENV_PYTHON=%PROJECT_DIR%.venv\Scripts\python.exe"

if exist "%VENV_PYTHON%" (
    "%VENV_PYTHON%" "%PROJECT_DIR%split_json_editor.py" %*
    exit /b %errorlevel%
)

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python or create the project .venv.
    pause
    exit /b 1
)

python "%PROJECT_DIR%split_json_editor.py" %*
endlocal
