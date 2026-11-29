#!/usr/bin/env bash
# One-click start on Linux/macOS: installs dependencies on first run, then opens the web app.
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null 2>&1; then
    exec uv run streamlit run app.py
fi
[[ -x .venv/bin/python ]] || python3 -m venv .venv
if [[ ! -f .venv/installed.txt ]]; then
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt && touch .venv/installed.txt
fi
exec .venv/bin/python -m streamlit run app.py
