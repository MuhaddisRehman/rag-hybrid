@echo off
rem One-click start on Windows: installs dependencies on first run, then opens the web app.
cd /d "%~dp0"
where uv >nul 2>nul
if %errorlevel%==0 (
    uv run streamlit run app.py
    goto :eof
)
if not exist .venv\Scripts\python.exe python -m venv .venv
if not exist .venv\installed.txt (
    .venv\Scripts\python -m pip install --upgrade pip
    .venv\Scripts\python -m pip install -r requirements.txt && echo ok> .venv\installed.txt
)
.venv\Scripts\python -m streamlit run app.py
