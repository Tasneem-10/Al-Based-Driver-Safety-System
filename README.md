# 🚗 Smart Driver Safety System

A Python-based real-time driver monitoring system designed to detect visual signs of driver fatigue and distraction using computer vision and machine learning.

The system uses OpenCV and MediaPipe to analyze facial landmarks, monitor eye closure, detect yawning, track head movements, and identify face visibility. It also uses a Decision Tree classifier to classify eye states based on personal calibration data.

## Features

### 1. Eye Closure Detection
- Detects whether the driver's eyes are open or closed.
- Uses Eye Aspect Ratio (EAR) to extract eye measurements.
- Performs personal eye calibration.
- Trains a Decision Tree classifier using open-eye and closed-eye calibration samples.
- Uses the trained model to predict the current eye state.
- Triggers an alert when eye closure exceeds the configured duration.

### 2. Head Movement Detection
- Monitors head position using facial landmarks.
- Detects looking down, turning, and tilting.
- Uses personal head calibration to establish a normal reference position.
- Triggers alerts when abnormal movements continue beyond the configured duration.

### 3. Yawn Detection
- Measures mouth opening using facial landmarks.
- Counts detected yawns.
- Triggers an alert after every three detected yawns.

### 4. Face Visibility Detection
- Detects when the driver's face disappears from the camera.
- Triggers an alert if the face remains undetected for a specified duration.

### 5. Automatic Alarm System
- Plays an audio warning when an alert is detected.
- Stops the alarm when all active warning conditions return to normal.
- Uses a dedicated audio channel to prevent overlapping alarm sounds.
- Includes a Test Alarm Sound button.

### 6. Interactive Dashboard
Displays:
- Driver monitoring status.
- Eye closure duration.
- Head position.
- Yawn count.
- Total alerts.
- Alert counters by category.
- Last detected event.

### 7. Car Mode
- Uses MediaPipe Selfie Segmentation.
- Separates the driver from the original background.
- Displays a car interior background.

### 8. Alert History
- Saves detected alerts in a CSV file.
- Records the date, time, and alert description.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- Scikit-learn
- Decision Tree Classifier
- NumPy
- Tkinter
- Pygame
- Pillow
- CSV
- Threading and Queue

## Machine Learning Approach

The project uses a Decision Tree classifier for eye-state classification.

### Data Collection
During personal calibration, the system collects EAR measurements in two stages:

1. Open Eyes: collects samples labeled as `0`.
2. Closed Eyes: collects samples labeled as `1`.

### Model Training
The collected samples are combined and used to train a Decision Tree classifier.

The classifier uses:

- Input feature: EAR value.
- Class 0: Eyes Open.
- Class 1: Eyes Closed.
- Maximum tree depth: 1.

### Prediction
After calibration, the trained model predicts whether the driver's eyes are open or closed using the current EAR measurement.

**Note:** The current implementation trains the classifier using personal calibration samples. It does not include a separate test dataset or reported model evaluation metrics.

## Project Structure

```text
Smart_Driver_Safety_System/
│
├── app.py
├── requirements.txt
├── README.md
├── alert_history.csv
│
└── assets/
    ├── car_background.jpg
    └── sounds/
        └── alarm.wav
```

## Installation

### Requirements
- Python 3.12
- Webcam
- Windows recommended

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
python -m venv .venv
```

### 4. Activate the Environment

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Application

```bash
python app.py
```

## How to Use

1. Connect the webcam.
2. Run the application.
3. Click START MONITORING.
4. Complete eye calibration by keeping your eyes open and then closing them when requested.
5. Complete head calibration.
6. The system starts monitoring the driver's eye state, head position, yawning, and face visibility.
7. Use the dashboard to monitor detected conditions and alerts.
8. Use TEST ALARM SOUND to test the audio.
9. Enable or disable CAR MODE when needed.
10. Click STOP MONITORING to stop the camera.

## Important Notes and Limitations

- Detection accuracy depends on camera quality and lighting conditions.
- Glasses and reflections may affect eye landmark detection.
- Head movement detection depends on facial landmark accuracy and calibration.
- The Decision Tree currently handles eye-state classification only.
- The system is an educational prototype and is not a replacement for certified vehicle safety systems.
- Calibration should be performed while the vehicle is safely parked.

## Project Goal

The goal of this project is to develop a real-time driver monitoring system that identifies visual signs of fatigue and distraction and provides timely audio alerts to support safer driving.

**Developed using Python, Computer Vision, and Machine Learning.**
