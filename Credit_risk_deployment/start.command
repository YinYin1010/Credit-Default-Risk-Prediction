#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
echo 'Opening Lending Lens at http://127.0.0.1:8000'
( sleep 2; open http://127.0.0.1:8000/ ) &
exec .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
