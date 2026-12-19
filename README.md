ده ملف `README.md` كامل من أول العنوان لحد آخر جزء، جاهز للنسخ مرة واحدة ❤️

```markdown
# 🚗 AI-Based Driver Safety System

An AI-based Driver Safety System developed using Python, OpenCV, MediaPipe, Tkinter, and Machine Learning.

The system monitors the driver's eyes and head position through a webcam to detect signs of drowsiness or distraction and provide audio alerts.

## ✨ Features

- **Eye Closure Detection:** Monitors eye closure using Eye Aspect Ratio (EAR).
- **Personal Eye Calibration:** Collects open-eye and closed-eye samples to train a Decision Tree classifier.
- **Head Movement Detection:** Monitors head position using Pitch, Yaw, and Roll angles.
- **Head Calibration:** Records the driver's normal head position as a reference.
- **No Face Detection:** Detects when the driver's face is not visible.
- **Audio Alerts:** Plays warning sounds when suspicious behavior is detected.
- **Car Mode:** Applies a car-style background using MediaPipe Selfie Segmentation.
- **Alert History:** Saves detected alerts in a CSV file.
- **Interactive Dashboard:** Displays camera feed, driver status, and alert statistics.

## 🛠️ Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- Tkinter
- Pygame
- Pillow
- Scikit-learn

## 📁 Project Structure

```text
Smart-Driver-Safety-System/
│
├── app.py
├── requirements.txt
├── README.md
│
└── assets/
    ├── car_background.jpg
    └── sounds/
        └── alarm.wav
```

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Tasneem-10/Al-Based-Driver-Safety-System.git
```

### 2. Open the Project Folder

```bash
cd Al-Based-Driver-Safety-System
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ How to Run

Run the application using:

```bash
python app.py
```

Make sure your webcam is connected and accessible.

## 🎯 How to Use

1. Start the application.
2. Click the Start Camera button.
3. Perform eye calibration:
   - Keep your eyes open during the OPEN phase.
   - Close your eyes during the CLOSED phase.
4. Perform head calibration while looking straight ahead.
5. The system will start monitoring your eyes and head movements.
6. Audio alerts will be triggered when suspicious behavior is detected.
7. Use Car Mode to enable the car-style camera background.

**Important:** Perform calibration while sitting normally, with your face clearly visible and the camera properly positioned.

## 📊 Alert History

The system automatically creates an `alert_history.csv` file to record detected alerts, including their dates and times.

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes. It is not a certified automotive safety system and should not replace safe driving practices or professional driver-monitoring systems.

## 👩‍💻 Author

**Tasneem Hany**

GitHub: [Tasneem-10](https://github.com/Tasneem-10)
```
