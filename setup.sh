#!/usr/bin/env bash
# Linux / macOS: create a virtual environment and install the libraries.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python tools/check_env.py
echo "Setup finished. Start the application with ./run.sh"
