#!/usr/bin/env bash
# Live camera. Extra options are passed on: ./run.sh --source 1 --mirror --debug
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then echo "Run ./setup.sh first."; exit 1; fi
exec .venv/bin/python -m ar_wordsearch --source 0 --words words.txt "$@"
