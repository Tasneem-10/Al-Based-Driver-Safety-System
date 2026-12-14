# 🚗 Smart Driver Safety System

A Python-based driver monitoring system designed to improve road safety by detecting signs of driver fatigue and distraction in real time.

The system uses **OpenCV** and **MediaPipe** to monitor the driver's eyes, head position, yawning, and face visibility. It provides audio alerts, a graphical dashboard, and alert history logging.

## 📌 Features

### 1. Eye Closure Detection
- Detects when the driver's eyes are closed.
- Uses Eye Aspect Ratio (EAR) to monitor eye closure.
- Includes personal eye calibration to determine open-eye and closed-eye values.
- Triggers an alert when eye closure exceeds the configured time limit.

### 2. Head Movement Detection
- Monitors the driver's head position.
- Detects unusual head movements, including looking down, turning, and tilting.
- Ignores ordinary head movements unless they are large or sustained.
- Triggers alerts when abnormal movements continue beyond the allowed time.

### 3. Yawn Detection
- Detects yawning by measuring mouth movement.
- Counts detected yawns.
- Triggers an alert after every three detected yawns.

### 4. Face Detection
- Monitors whether the driver's face is visible.
- Detects when the face disappears from the camera.
- Triggers an alert if the face remains undetected for a certain period.

### 5. Automatic Alarm Control
- Plays an alarm when a safety warning is detected.
- Stops the alarm automatically when all active warning conditions return to normal.
- Uses a single audio channel to prevent overlapping alarm sounds.
- Restarts the alarm when a new alert event occurs.
- Includes a Test Alarm Sound button.

### 6. Interactive Driver Dashboard
The system provides a Tkinter-based graphical interface displaying:

- Driver monitoring status.
- Eye closure duration.
- Head position.
- Yawn count.
- Total alerts.
- Individual alert counters for:
  - Eye Closure
  - Head Movement
  - Yawning
  - Face Not Detected
- Last detected event.

### 7. Car Mode
- Provides a car-style camera background.
- Uses MediaPipe Selfie Segmentation to separate the driver from the background.
- Allows the user to turn Car Mode on or off.

### 8. Alert History
- Saves detected alerts in a CSV file.
- Records alert information for later review.

---

## 🛠️ Technologies Used

- Python
- OpenCV
- MediaPipe
- Tkinter
- Pygame
- NumPy
- Pillow
- CSV File Handling
- Threading and Queue

---

## 📂 Project Structure

```text
Smart_Driver_Safety_System/
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
├── alert_history.csv
│
└── assets/
    ├── car_background.jpg
    │
    └── sounds/
        └── alarm.wav
```

---

## ⚙️ Installation

### Requirements

- Python 3.12
- Webcam
- Working microphone is not required.
- Windows operating system is recommended.

### Step 1: Clone the Repository

```bash
git clone YOUR_REPOSITORY_LINK
```

### Step 2: Open the Project Folder

```bash
cd Smart_Driver_Safety_System
```

### Step 3: Create a Virtual Environment (Optional)

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
python app.py
```

---

## 🎮 How to Use

1. Connect your webcam.
2. Run the application.
3. Click **START MONITORING** to begin driver monitoring.
4. Complete the eye calibration process by following the on-screen instructions.
5. The system will start monitoring the driver's eyes, head position, yawning, and face visibility.
6. Audio alerts will be triggered when a warning condition is detected.
7. The dashboard will display the driver's status and alert statistics.
8. Click **TEST ALARM SOUND** to test the alarm.
9. Click **CAR MODE ON/OFF** to enable or disable the car background effect.
10. Click **STOP MONITORING** to stop the system.

---

## 🧠 How the System Works

### Eye Aspect Ratio (EAR)

The system uses the Eye Aspect Ratio to estimate whether the driver's eyes are open or closed.

EAR is calculated using distances between specific facial landmarks around the eyes.

A lower EAR value generally indicates that the eyes are closing.

### Personal Eye Calibration

The system performs calibration in two phases:

1. **Open Eyes:** Collects eye measurements while the driver keeps their eyes open.
2. **Closed Eyes:** Collects eye measurements while the driver closes their eyes.

The collected values are used to calculate a personalized eye closure threshold.

### Head Position Detection

MediaPipe Face Mesh provides facial landmarks that help estimate the driver's head position.

The system monitors head movements and checks whether they exceed the configured thresholds for a specific duration.

### Yawn Detection

The system measures the distance between the upper and lower lips.

When the mouth remains sufficiently open for the required duration, a yawn is detected and counted.

### Face Visibility Detection

The system checks whether facial landmarks are detected by MediaPipe.

If the face is missing for longer than the configured time, the system generates an alert.

### Alarm Management

When an alert occurs, the system plays the alarm sound.

The alarm automatically stops when all active warning conditions have returned to normal.

### Alert Logging

Detected alerts are stored in `alert_history.csv` to keep a record of system events.

---

## ⚙️ Important Configuration Values

The following constants control the system's detection behavior:

| Variable | Description |
|---|---|
| `CAMERA_INDEX` | Selects the webcam. |
| `EYE_LIMIT` | Eye closure alert duration. |
| `HEAD_LIMIT` | Head movement alert duration. |
| `YAWN_LIMIT` | Required duration for yawn detection. |
| `NO_FACE_LIMIT` | Time allowed without detecting a face. |
| `HEAD_DOWN_THRESHOLD` | Threshold for looking down. |
| `HEAD_TURN_THRESHOLD` | Threshold for head turning. |
| `HEAD_TILT_THRESHOLD` | Threshold for head tilting. |
| `ALERT_GAP` | Minimum time interval between repeated alerts. |
| `CAMERA_WIDTH` | Camera frame width. |
| `CAMERA_HEIGHT` | Camera frame height. |
| `FRAME_DELAY` | Delay between interface updates. |

---

## ⚠️ Limitations

- Detection accuracy depends on camera quality and lighting conditions.
- Face detection may be affected by extreme head angles or face obstruction.
- Glasses and reflections may affect eye detection accuracy.
- The system is a student project and should not replace professional driver safety systems.
- Drivers should complete calibration while the vehicle is safely parked.

---

## 🎯 Project Goal

The main goal of this project is to develop an interactive driver monitoring system that detects potential signs of fatigue and distraction and provides timely audio warnings to help improve driving safety.

---

## 👨‍💻 Developed Using Python

**Smart Driver Safety System – Driver Monitoring and Fatigue Detection Project.**
