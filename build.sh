#!/bin/sh
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pyinstaller
.venv/bin/python -m PyInstaller --noconfirm --clean --onefile --windowed --name SUNP-Encoder \
  --icon assets/icon.ico --runtime-hook packaging/rthook_env.py sunp_encoder.py
echo "Built dist/SUNP-Encoder"
