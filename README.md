# Smart Driver Safety System — Interactive Edition

## Features
- Live webcam preview in a desktop dashboard.
- Eye closure duration (EAR) and possible yawn estimation.
- Head-down and abnormal head-tilt indicators.
- Warning if the face remains missing after being detected.
- Custom alarm WAV file support and TEST ALARM button.
- In-car style camera HUD, live status cards, counters, and CSV event log.

## Install and run (Windows / Python 3.12)
Open PowerShell in this folder:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

## Add your own sound
Put a WAV file at `assets/sounds/alarm.wav`. Use TEST ALARM SOUND to check it.

## Important limitation
A webcam cannot confirm sleep, fainting, or a medical emergency. This prototype estimates visual indicators such as prolonged eye closure, head-down posture, head tilt, and face missing. These may also happen during normal movement or because of camera angle/lighting. This is an educational demo, not a certified vehicle safety device. Phone detection is not included in this version.
