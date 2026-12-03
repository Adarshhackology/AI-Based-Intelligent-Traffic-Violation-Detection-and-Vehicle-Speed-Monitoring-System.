#!/usr/bin/env bash
set -e
if [ ! -d ".venv" ]; then
  echo "First-time setup: creating .venv and installing dependencies..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt || .venv/bin/pip install -r requirements-cpu.txt
fi
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
fi
echo "Starting Smart Traffic AI Streamlit GUI at http://localhost:8501 ..."
.venv/bin/python -m streamlit run app.py --server.port 8501
