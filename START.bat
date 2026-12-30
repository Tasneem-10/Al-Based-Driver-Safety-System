@echo off
setlocal
cd /d "%~dp0"
if not exist requirements.txt goto incomplete
if not exist app.py goto incomplete
if exist ".venv\Scripts\python.exe" goto setup
py -3.12 -m venv .venv
if errorlevel 1 py -3.11 -m venv .venv
if not exist ".venv\Scripts\python.exe" goto failed
:setup
if exist ".venv\installed" goto run
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import cv2, mediapipe, sklearn, pygame, PIL, tkinter"
if errorlevel 1 goto failed
echo ok > ".venv\installed"
:run
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto failed
exit /b
:incomplete
echo Extract the entire ZIP first.
pause
exit /b 1
:failed
echo Check Python 3.12 or 3.11, internet for setup and the error above.
pause
