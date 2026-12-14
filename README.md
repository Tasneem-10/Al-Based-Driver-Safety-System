# 🚗 Smart Driver Safety System

A Python desktop application that uses a webcam and computer vision to monitor selected driver behaviors and provide visual and sound alerts.

## 📌 Project Overview

The Smart Driver Safety System is a student project built with Python, OpenCV, MediaPipe, Tkinter, and Pygame.

It analyzes webcam frames to estimate eye openness, mouth opening, head position, and whether a face is visible. When a configured condition lasts long enough, the application displays an alert, plays an alarm, and records the event in a CSV file.

> **Important:** This is an educational prototype, not a certified automotive safety product. It must not be relied on as the only protection against drowsy or distracted driving. Test it only in a safe, stationary setting.

## ✨ Features

- **Eye-Closure Monitoring:** Calculates the Eye Aspect Ratio (EAR) using facial landmarks. The application performs personal calibration with eyes open and closed. If the smoothed eye measurement remains below the personal threshold for 2.5 seconds, an alert is generated.
- **Head-Position Monitoring:** Uses facial landmarks to estimate pitch, yaw, and roll relative to a calibrated neutral head position.
- **Head-Down Alert:** Detects sustained downward head movement.
- **Head-Turn Alert:** Detects sustained left or right head movement.
- **Head-Tilt Alert:** Detects sustained sideways head tilt.
- **Yawn Counting:** Estimates mouth opening and counts a yawn when the opening lasts long enough. An alert is generated after every third counted yawn.
- **Face-Visibility Alert:** Generates an alert if a face is not detected for the configured period.
- **Car Mode:** Uses MediaPipe Selfie Segmentation to separate the person from the background and display a car-interior background.
- **Sound Controls:** Allows users to test and mute the alarm. When a new alert is accepted, the current alarm stops and the same sound restarts from the beginning, preventing overlapping sounds.
- **Alert History:** Saves the date, time, and alert name in a CSV file.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| OpenCV | Webcam capture and image processing |
| MediaPipe Face Mesh | Facial landmark detection |
| MediaPipe Selfie Segmentation | Background replacement in Car Mode |
| Tkinter | Desktop graphical user interface |
| Pygame | Alarm sound playback |
| NumPy | Numerical and image-array operations |
| Pillow | Displaying camera frames in Tkinter |
| CSV | Saving alert history |
| Threading & Queue | Background camera processing and communication with the interface |

## 📂 Project Structure

```text
Smart_Driver_Safety_System/
│
├── app.py
├── requirements.txt
├── README.md
│
├── assets/
│   ├── car_background.jpg
│   │
│   └── sounds/
│       └── alarm.wav
│
└── alert_history.csv
```

**Note:** `alert_history.csv` is created automatically when the first alert is recorded.

## ⚙️ Requirements

- Windows 10 or Windows 11.
- Python 3.12 (recommended).
- A working webcam.
- Speakers or headphones.
- Internet connection for installing the required libraries.

## 📥 Installation

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_LINK
```

### 2. Open the Project Folder

```bash
cd Smart_Driver_Safety_System
```

### 3. Create a Virtual Environment

```bash
py -3.12 -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python app.py
```

## ▶️ How to Use

1. Run `app.py`.
2. Press **START MONITORING** to open the webcam.
3. Follow the calibration instructions:
   - Keep your eyes open during the open-eye calibration.
   - Close your eyes during the closed-eye calibration.
   - Keep your head in a neutral, forward-facing position during head calibration.
4. After calibration, the application starts monitoring.
5. Use **CAR MODE** to enable or disable the car-background effect.
6. Use **TEST ALARM SOUND** to test the alarm.
7. Use **MUTE ALARM** to mute or unmute alerts.
8. Press **STOP MONITORING** to stop the webcam.
9. Check `alert_history.csv` to view recorded alerts.

For better results, keep the camera stable, position your face clearly in the frame, and use adequate lighting.

## 🧠 How the Detection Works

### 1. Eye Aspect Ratio (EAR)

The system uses six facial landmarks around each eye to calculate the Eye Aspect Ratio.

```text
EAR = (Vertical Distance 1 + Vertical Distance 2)
      / (2 × Horizontal Distance)
```

When the eye closes, the vertical distances become smaller, so the EAR value decreases.

The system performs personal calibration by recording:
- Average EAR while the eyes are open.
- Average EAR while the eyes are closed.

The personal threshold is calculated as:

```text
Eye Threshold = (Open-Eye Average + Closed-Eye Average) / 2
```

If the smoothed EAR stays below this threshold for at least 2.5 seconds, an eye-closure alert is generated.

### 2. Head Position Detection

The system uses facial landmarks to estimate three head movements:

- **Pitch:** Up and down head movement.
- **Yaw:** Left and right head movement.
- **Roll:** Sideways head tilt.

The system first records the normal head position during calibration. Later measurements are compared with this baseline.

### 3. Yawn Detection

The system calculates a mouth-opening ratio using the vertical distance between the lips divided by the horizontal mouth width.

If the mouth remains open above the configured threshold for 1.5 seconds, one yawn is counted.

An alert is generated after every three counted yawns.

### 4. Face Visibility Detection

If MediaPipe cannot detect a face, a timer starts. If the face remains undetected for 4 seconds, a face-not-detected alert is generated.

### 5. Car Mode

Car Mode uses MediaPipe Selfie Segmentation to separate the person from the background and replace the original background with a car-interior image.

This is a visual effect and does not change the facial detection calculations.

### 6. Alert and Sound System

When an alert is detected:
1. The dashboard is updated.
2. The total alert counter increases.
3. The event is saved in the CSV history.
4. If sound is enabled, the current alarm stops.
5. The alarm restarts from the beginning.

Only one alarm plays at a time. A new accepted alert interrupts the current sound and restarts it.

## ⚙️ Important Configuration Values

| Constant | Value | Description |
|---|---:|---|
| `EYE_LIMIT` | 2.5 seconds | Eye-closure duration before alert |
| `HEAD_LIMIT` | 3.5 seconds | Head-down duration |
| `HEAD_TURN_LIMIT` | 4 seconds | Head movement duration |
| `YAWN_LIMIT` | 1.5 seconds | Mouth-opening duration |
| `NO_FACE_LIMIT` | 4 seconds | Face-not-detected duration |
| `NORMAL_TIME` | 2 seconds | Time required before the same event can be detected again |
| `CAMERA_WIDTH` | 640 | Camera frame width |
| `CAMERA_HEIGHT` | 480 | Camera frame height |

These are experimental project settings, not medically or scientifically certified thresholds.

## 🐛 Troubleshooting

**Camera does not open**
- Close other applications that may be using the webcam.
- Check Windows camera permissions.
- Try another camera index if necessary.

**Alarm sound does not work**
- Check the system volume.
- Make sure `assets/sounds/alarm.wav` exists.
- Use the TEST ALARM SOUND button.

**Face detection is unstable**
- Improve the lighting.
- Keep the full face visible.
- Avoid strong reflections on glasses.
- Keep the camera stable.

**Car Mode does not work**
- Make sure `assets/car_background.jpg` exists in the assets folder.

**Missing Python libraries**
- Activate the correct virtual environment.
- Run `pip install -r requirements.txt`.

## ⚠️ Limitations

- Facial landmark detection can be affected by lighting, camera angle, glasses, reflections, and partial face obstruction.
- EAR and mouth-opening ratios are geometric estimates, not medical measurements.
- False alerts and missed detections are possible.
- The system does not control the vehicle or guarantee driver safety.
- This project is an educational prototype and is not a certified driver-safety device.

## Project Summary

The Smart Driver Safety System is a Python-based driver-monitoring prototype that uses computer vision and facial landmarks to estimate eye closure, yawning, head movement, and face visibility.

It combines OpenCV and MediaPipe for detection, Tkinter for the graphical interface, Pygame for sound alerts, and CSV for recording alert history.

The project demonstrates how computer vision can be used to build a real-time monitoring application.
