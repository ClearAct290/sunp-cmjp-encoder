@echo off
cd /d "%~dp0"
python -m venv .venv || goto fail
.venv\Scripts\python -m pip install -r requirements.txt pyinstaller || goto fail
.venv\Scripts\python -m PyInstaller --noconfirm --clean --onefile --windowed --name SUNP-Encoder --icon assets\icon.ico sunp_encoder.py || goto fail
echo Built dist\SUNP-Encoder.exe
pause
exit /b 0
:fail
echo Build failed.
pause
exit /b 1
