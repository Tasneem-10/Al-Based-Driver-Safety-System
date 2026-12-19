import os
import csv
import time
import math
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
import pygame
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from sklearn.tree import DecisionTreeClassifier

# =========================================================
# 1. SETTINGS
# =========================================================

CAMERA_INDEX = 0
CAMERA_SIZE = (640, 480)
UI_REFRESH_MS = 30

EYE_ALERT_SECONDS = 2.5
HEAD_DOWN_SECONDS = 3.5
HEAD_TURN_SECONDS = 4.0
NO_FACE_SECONDS = 4.0
NORMAL_RESET_SECONDS = 2.0

OPEN_CALIBRATION_SECONDS = 2.0
CLOSED_CALIBRATION_SECONDS = 1.5
HEAD_CALIBRATION_SECONDS = 2.0

HEAD_DOWN_LIMIT = 0.18
HEAD_TURN_LIMIT = 0.28
HEAD_TILT_LIMIT = 30.0

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALARM_PATH = os.path.join(BASE_DIR, "assets", "sounds", "alarm.wav")
CAR_IMAGE_PATH = os.path.join(BASE_DIR, "assets", "car_background.jpg")
LOG_PATH = os.path.join(BASE_DIR, "alert_history.csv")

mp_face = mp.solutions.face_mesh
mp_segmentation = mp.solutions.selfie_segmentation

# MediaPipe face landmark indexes
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
LEFT_EYE_CENTER = 159
RIGHT_EYE_CENTER = 386
LEFT_FACE_CORNER = 33
RIGHT_FACE_CORNER = 263
NOSE = 1
CHIN = 152

# =========================================================
# 2. COMPUTER VISION HELPERS
# =========================================================

def point(landmarks, index, width, height):
    """Convert a normalized MediaPipe point to pixel coordinates."""
    p = landmarks[index]
    return int(p.x * width), int(p.y * height)

def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def eye_aspect_ratio(landmarks, indexes, width, height):
    """Calculate EAR: a smaller value usually means a more closed eye."""
    p = [point(landmarks, i, width, height) for i in indexes]
    horizontal = distance(p[0], p[3])

    if horizontal == 0:
        return 0.0

    vertical_one = distance(p[1], p[5])
    vertical_two = distance(p[2], p[4])
    return (vertical_one + vertical_two) / (2 * horizontal)

def get_eye_value(landmarks, width, height):
    left = eye_aspect_ratio(landmarks, LEFT_EYE, width, height)
    right = eye_aspect_ratio(landmarks, RIGHT_EYE, width, height)
    return (left + right) / 2

def get_head_values(landmarks, width, height):
    left_eye = point(landmarks, LEFT_EYE_CENTER, width, height)
    right_eye = point(landmarks, RIGHT_EYE_CENTER, width, height)
    nose = point(landmarks, NOSE, width, height)
    chin = point(landmarks, CHIN, width, height)
    left_corner = point(landmarks, LEFT_FACE_CORNER, width, height)
    right_corner = point(landmarks, RIGHT_FACE_CORNER, width, height)

    eye_center = ( (left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2 )
    face_height = distance(eye_center, chin)
    eye_width = distance(left_corner, right_corner)

    if face_height == 0 or eye_width == 0:
        return None

    pitch = (nose[1] - eye_center[1]) / face_height
    yaw = (nose[0] - eye_center[0]) / eye_width
    roll = math.degrees(math.atan2( right_corner[1] - left_corner[1], right_corner[0] - left_corner[0] ))
    return pitch, yaw, roll

def make_car_background(width, height):
    """Load the supplied car image, or create a simple fallback."""
    image = cv2.imread(CAR_IMAGE_PATH)
    if image is not None:
        return cv2.resize(image, (width, height))

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (55, 65, 72)
    cv2.rectangle(image, (55, 25), (width - 55, int(height * .68)), (125, 150, 160), -1)
    cv2.rectangle(image, (0, int(height * .70)), (width, height), (30, 35, 42), -1)
    cv2.ellipse(image, (width // 2, int(height * .92)), (105, 105), 0, 0, 360, (18, 22, 27), 18)
    return image

# =========================================================
# 3. MAIN APPLICATION
# =========================================================

class DriverSafetyApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SMART DRIVER SAFETY SYSTEM")
        self.root.geometry("1250x780")
        self.root.minsize(1100, 700)
        self.root.configure(bg="#101820")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.camera = None
        self.face_mesh = None
        self.segmenter = None
        self.camera_running = False
        self.car_mode = False

        self.alarm = None
        self.alarm_channel = None
        self.setup_sound()

        self.eye_model = None
        self.eye_open_samples = []
        self.eye_closed_samples = []
        self.eye_stage = "OPEN"
        self.eye_stage_start = None
        self.eye_calibrated = False
        self.eye_history = []
        self.eye_value = 0.0
        self.eye_threshold = 0.18
        self.eye_started = None

        self.head_samples = []
        self.head_calibration_start = None
        self.head_calibrated = False
        self.base_pitch = None
        self.base_yaw = None
        self.base_roll = None
        self.head_started = None
        self.turn_started = None

        self.no_face_started = None
        self.active_conditions = set()
        self.alerted_conditions = set()
        self.normal_since = {}

        self.total_alerts = 0
        self.alert_counts = { "Eye Closure": 0, "Head Movement": 0, "Face Not Detected": 0 }
        self.driver_status = "READY"
        self.eye_status = "NORMAL"
        self.head_status = "NORMAL"
        self.last_event = "No alerts yet"

        self.car_background = make_car_background(*CAMERA_SIZE)
        self.build_interface()
        self.root.after(UI_REFRESH_MS, self.update_frame)

    # -----------------------------------------------------
    # Interface
    # -----------------------------------------------------

    def build_interface(self):
        header = tk.Frame(self.root, bg="#172B3A", height=85)
        header.pack(fill="x")
        header.pack_propagate(False)

        tk.Label( header, text="SMART DRIVER SAFETY SYSTEM", font=("Arial", 22, "bold"), fg="#00D9FF", bg="#172B3A" ).pack(pady=(10, 0))
        tk.Label( header, text="REAL-TIME DRIVER MONITORING", font=("Arial", 10), fg="#B0BEC5", bg="#172B3A" ).pack()

        main = tk.Frame(self.root, bg="#101820")
        main.pack(fill="both", expand=True, padx=12, pady=12)

        left = tk.Frame(main, bg="#172B3A", width=700)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        left.pack_propagate(False)

        tk.Label( left, text="LIVE CAMERA", font=("Arial", 15, "bold"), fg="#00D9FF", bg="#172B3A" ).pack(pady=12)

        self.camera_label = tk.Label( left, text="CAMERA IS NOT RUNNING", font=("Arial", 16, "bold"), fg="#78909C", bg="#0B1117" )
        self.camera_label.pack(padx=12, pady=8, fill="both", expand=True)

        self.camera_status = tk.Label( left, text="CAMERA STATUS: STOPPED", font=("Arial", 11, "bold"), fg="#FF5252", bg="#172B3A" )
        self.camera_status.pack(pady=10)

        right = tk.Frame(main, bg="#101820", width=390)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label( right, text="DRIVER DASHBOARD", font=("Arial", 16, "bold"), fg="#00D9FF", bg="#101820" ).pack(pady=8)

        self.cards = {}
        for key, title, value in [
            ("status", "DRIVER STATUS", "READY"),
            ("eyes", "EYE CLOSURE", "NORMAL"),
            ("head", "HEAD POSITION", "NORMAL"),
            ("alerts", "TOTAL ALERTS", "0")
        ]:
            self.cards[key] = self.create_card(right, title, value)

        self.count_label = tk.Label( right, text="EYE: 0 | HEAD: 0 | FACE: 0", font=("Arial", 9, "bold"), fg="#B0BEC5", bg="#172B3A", pady=7 )
        self.count_label.pack(fill="x", padx=10, pady=4)

        tk.Label( right, text="CONTROL PANEL", font=("Arial", 14, "bold"), fg="#00D9FF", bg="#101820" ).pack(pady=(10, 6))

        self.make_button(right, "START MONITORING", "#00A86B", self.start_camera)
        self.make_button(right, "STOP MONITORING", "#D32F2F", self.stop_camera)
        self.car_button = self.make_button( right, "CAR MODE OFF", "#455A64", self.toggle_car_mode )

        self.last_event_label = tk.Label( right, text="LAST EVENT: No alerts yet", font=("Arial", 9, "bold"), fg="#B0BEC5", bg="#101820", wraplength=350 )
        self.last_event_label.pack(pady=8)

    def create_card(self, parent, title, value):
        card = tk.Frame(parent, bg="#172B3A", height=57)
        card.pack(fill="x", padx=10, pady=3)
        card.pack_propagate(False)
        tk.Label( card, text=title, font=("Arial", 9, "bold"), fg="#90A4AE", bg="#172B3A" ).pack(pady=(5, 0))
        value_label = tk.Label( card, text=value, font=("Arial", 14, "bold"), fg="#00D9FF", bg="#172B3A" )
        value_label.pack()
        return value_label

    def make_button(self, parent, text, color, command):
        button = tk.Button(
            parent, text=text, font=("Arial", 10, "bold"),
            bg=color, fg="white", activebackground=color,
            activeforeground="white", relief="flat",
            cursor="hand2", command=command, height=1
        )
        button.pack(fill="x", padx=10, pady=3)
        return button

    # -----------------------------------------------------
    # Sound and logging
    # -----------------------------------------------------

    def setup_sound(self):
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            if os.path.isfile(ALARM_PATH):
                self.alarm = pygame.mixer.Sound(ALARM_PATH)
                self.alarm_channel = pygame.mixer.Channel(0)
        except Exception as error:
            print("Sound initialization warning:", error)

    def play_alarm(self):
        try:
            if self.alarm and self.alarm_channel:
                self.alarm_channel.stop()
                self.alarm_channel.play(self.alarm)
            else:
                self.root.bell()
        except Exception as error:
            print("Alarm playback warning:", error)

    def stop_alarm(self):
        try:
            if self.alarm_channel:
                self.alarm_channel.stop()
        except Exception:
            pass

    def save_alert(self, event_name):
        new_file = not os.path.exists(LOG_PATH)
        try:
            with open(LOG_PATH, "a", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                if new_file:
                    writer.writerow(["Date", "Time", "Alert"])
                now = datetime.now()
                writer.writerow([ now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), event_name ])
        except Exception as error:
            print("CSV logging warning:", error)

    # -----------------------------------------------------
    # Camera start and stop
    # -----------------------------------------------------

    def reset_calibration(self):
        self.eye_model = None
        self.eye_open_samples.clear()
        self.eye_closed_samples.clear()
        self.eye_stage = "OPEN"
        self.eye_stage_start = None
        self.eye_calibrated = False
        self.eye_history.clear()
        self.eye_value = 0.0
        self.eye_threshold = 0.18
        self.eye_started = None

        self.head_samples.clear()
        self.head_calibration_start = None
        self.head_calibrated = False
        self.base_pitch = self.base_yaw = self.base_roll = None
        self.head_started = self.turn_started = None

        self.no_face_started = None
        self.active_conditions.clear()
        self.alerted_conditions.clear()
        self.normal_since.clear()
        self.total_alerts = 0
        for key in self.alert_counts:
            self.alert_counts[key] = 0

    def start_camera(self):
        if self.camera_running:
            return

        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(CAMERA_INDEX)

        if not camera.isOpened():
            messagebox.showerror("Camera Error", "Unable to open camera.")
            return

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
        self.camera = camera

        try:
            self.face_mesh = mp_face.FaceMesh( max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.5, min_tracking_confidence=0.5 )
            self.segmenter = mp_segmentation.SelfieSegmentation( model_selection=1 )
        except Exception as error:
            self.camera.release()
            self.camera = None
            messagebox.showerror("MediaPipe Error", str(error))
            return

        self.reset_calibration()
        self.camera_running = True
        self.driver_status = "CALIBRATING"
        self.camera_status.config( text="CAMERA STATUS: RUNNING", fg="#00E676" )

    def stop_camera(self):
        self.camera_running = False
        self.stop_alarm()

        if self.camera is not None:
            self.camera.release()
            self.camera = None
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None
        if self.segmenter is not None:
            self.segmenter.close()
            self.segmenter = None

        self.active_conditions.clear()
        self.driver_status = "STOPPED"
        self.camera_status.config( text="CAMERA STATUS: STOPPED", fg="#FF5252" )
        self.camera_label.config( image="", text="CAMERA IS NOT RUNNING", fg="#78909C" )
        self.camera_label.image = None

    # -----------------------------------------------------
    # Personal eye and head calibration
    # -----------------------------------------------------

    def calibrate_eyes(self, value, now):
        if self.eye_stage_start is None:
            self.eye_stage_start = now

        if self.eye_stage == "OPEN":
            self.eye_open_samples.append(value)
            self.driver_status = "OPEN EYES CALIBRATION"
            duration = OPEN_CALIBRATION_SECONDS
        else:
            self.eye_closed_samples.append(value)
            self.driver_status = "CLOSE EYES CALIBRATION"
            duration = CLOSED_CALIBRATION_SECONDS

        if now - self.eye_stage_start < duration:
            return

        samples = (self.eye_open_samples if self.eye_stage == "OPEN" else self.eye_closed_samples)
        if len(samples) < 5:
            samples.clear()
            self.eye_stage_start = now
            return

        if self.eye_stage == "OPEN":
            self.eye_stage = "CLOSED"
            self.eye_stage_start = now
            return

        open_avg = float(np.mean(self.eye_open_samples))
        closed_avg = float(np.mean(self.eye_closed_samples))

        if open_avg <= closed_avg or open_avg - closed_avg < 0.025:
            self.eye_open_samples.clear()
            self.eye_closed_samples.clear()
            self.eye_stage = "OPEN"
            self.eye_stage_start = now
            self.driver_status = "RETRY EYE CALIBRATION"
            return

        data = self.eye_open_samples + self.eye_closed_samples
        labels = ([0] * len(self.eye_open_samples) + [1] * len(self.eye_closed_samples))

        self.eye_model = DecisionTreeClassifier( max_depth=1, random_state=42 )
        self.eye_model.fit([[x] for x in data], labels)
        self.eye_threshold = (open_avg + closed_avg) / 2
        self.eye_calibrated = True
        self.eye_stage = "DONE"
        self.eye_history.clear()
        self.driver_status = "EYE CALIBRATION DONE"
        print("Eye Decision Tree trained successfully.")

    def calibrate_head(self, values, now):
        if self.head_calibration_start is None:
            self.head_calibration_start = now
            self.head_samples.clear()

        self.head_samples.append(values)
        self.driver_status = "CALIBRATING HEAD"

        if now - self.head_calibration_start >= HEAD_CALIBRATION_SECONDS:
            if len(self.head_samples) < 5:
                self.head_calibration_start = now
                self.head_samples.clear()
                return

            averages = np.mean(self.head_samples, axis=0)
            self.base_pitch, self.base_yaw, self.base_roll = averages
            self.head_calibrated = True
            self.driver_status = "MONITORING"
            print("Head calibration completed.")

    # -----------------------------------------------------
    # Detection logic
    # -----------------------------------------------------

    def detect_eyes(self, landmarks, width, height, now):
        value = get_eye_value(landmarks, width, height)
        self.eye_history.append(value)
        if len(self.eye_history) > 5:
            self.eye_history.pop(0)
        self.eye_value = float(np.mean(self.eye_history))

        if not self.eye_calibrated:
            self.calibrate_eyes(self.eye_value, now)
            self.eye_status = "CALIBRATING: " + self.eye_stage
            return

        closed = self.eye_model.predict([[self.eye_value]])[0] == 1
        if closed:
            self.active_conditions.add("eye")
            if self.eye_started is None:
                self.eye_started = now
            elapsed = now - self.eye_started
            self.eye_status = f"CLOSED: {elapsed:.1f} sec"
            if elapsed >= EYE_ALERT_SECONDS:
                self.raise_alert("EYE CLOSURE", "eye")
        else:
            self.active_conditions.discard("eye")
            self.eye_started = None
            self.eye_status = "NORMAL"
            self.reset_alert("eye")

    def detect_head(self, landmarks, width, height, now):
        values = get_head_values(landmarks, width, height)
        if values is None:
            return

        if not self.head_calibrated:
            if self.eye_calibrated:
                self.calibrate_head(values, now)
            return

        pitch, yaw, roll = values
        pitch_change = pitch - self.base_pitch
        yaw_change = yaw - self.base_yaw
        roll_change = roll - self.base_roll

        if pitch_change > HEAD_DOWN_LIMIT:
            self.active_conditions.add("head")
            if self.head_started is None:
                self.head_started = now
            if now - self.head_started >= HEAD_DOWN_SECONDS:
                self.head_status = "HEAD DOWN"
                self.raise_alert("HEAD DOWN", "head")
        else:
            self.active_conditions.discard("head")
            self.head_started = None
            self.reset_alert("head")

        turned = abs(yaw_change) > HEAD_TURN_LIMIT
        tilted = abs(roll_change) > HEAD_TILT_LIMIT

        if turned or tilted:
            self.active_conditions.add("turn")
            if self.turn_started is None:
                self.turn_started = now
            if now - self.turn_started >= HEAD_TURN_SECONDS:
                if turned:
                    self.head_status = ( "TURNED RIGHT" if yaw_change > 0 else "TURNED LEFT" )
                    self.raise_alert("HEAD TURN", "turn")
                else:
                    self.head_status = "HEAD TILTED"
                    self.raise_alert("HEAD TILT", "turn")
        else:
            self.active_conditions.discard("turn")
            self.turn_started = None
            self.reset_alert("turn")

        if "head" not in self.active_conditions and "turn" not in self.active_conditions:
            self.head_status = "NORMAL"

    def detect_missing_face(self, now):
        if self.no_face_started is None:
            self.no_face_started = now
        self.driver_status = "NO FACE"

        if now - self.no_face_started >= NO_FACE_SECONDS:
            self.active_conditions.add("face")
            self.raise_alert("FACE NOT DETECTED", "face")

    # -----------------------------------------------------
    # Alert control
    # -----------------------------------------------------

    def raise_alert(self, message, key):
        if key in self.alerted_conditions:
            return

        self.alerted_conditions.add(key)
        self.normal_since.pop(key, None)
        self.total_alerts += 1
        self.last_event = message

        if key == "eye":
            self.alert_counts["Eye Closure"] += 1
        elif key in ("head", "turn"):
            self.alert_counts["Head Movement"] += 1
        elif key == "face":
            self.alert_counts["Face Not Detected"] += 1

        self.play_alarm()
        self.save_alert(message)
        self.last_event_label.config(text="LAST EVENT: " + message)

    def reset_alert(self, key):
        if key not in self.alerted_conditions:
            return

        if key not in self.normal_since:
            self.normal_since[key] = time.time()
        elif time.time() - self.normal_since[key] >= NORMAL_RESET_SECONDS:
            self.alerted_conditions.discard(key)
            self.normal_since.pop(key, None)

    def update_alarm(self):
        if not self.active_conditions:
            self.stop_alarm()

    # -----------------------------------------------------
    # Car background and drawing
    # -----------------------------------------------------

    def add_car_background(self, frame):
        results = self.segmenter.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mask = results.segmentation_mask
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        mask = np.clip((mask - 0.15) / 0.70, 0, 1)
        mask = cv2.GaussianBlur(mask.astype(np.float32), (15, 15), 0)
        mask = mask[:, :, None]

        combined = frame.astype(np.float32) * mask
        combined += self.car_background.astype(np.float32) * (1 - mask)
        return np.clip(combined, 0, 255).astype(np.uint8)

    def draw_overlay(self, frame, landmarks):
        height, width = frame.shape[:2]
        for item in landmarks:
            x, y = int(item.x * width), int(item.y * height)
            cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)

        message = "MONITORING" if self.eye_calibrated and self.head_calibrated else self.driver_status
        color = (0, 255, 0) if message == "MONITORING" else (0, 200, 255)
        cv2.putText(frame, message, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"EAR: {self.eye_value:.3f}", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"LIMIT: {self.eye_threshold:.3f}", (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # -----------------------------------------------------
    # Main camera update loop
    # -----------------------------------------------------

    def process_camera(self):
        success, frame = self.camera.read()
        if not success:
            return None

        frame = cv2.resize(frame, CAMERA_SIZE)
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        now = time.time()

        if result.multi_face_landmarks:
            self.no_face_started = None
            self.active_conditions.discard("face")
            self.reset_alert("face")
            landmarks = result.multi_face_landmarks[0].landmark

            self.detect_eyes(landmarks, frame.shape[1], frame.shape[0], now)
            self.detect_head(landmarks, frame.shape[1], frame.shape[0], now)
            self.draw_overlay(frame, landmarks)
        else:
            self.detect_missing_face(now)

        if self.car_mode:
            frame = self.add_car_background(frame)

        self.update_alarm()
        return frame

    def toggle_car_mode(self):
        self.car_mode = not self.car_mode
        self.car_button.config( text="CAR MODE ON" if self.car_mode else "CAR MODE OFF", bg="#00A86B" if self.car_mode else "#455A64" )

    def update_frame(self):
        if self.camera_running:
            try:
                frame = self.process_camera()
                if frame is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = ImageTk.PhotoImage(Image.fromarray(rgb))
                    self.camera_label.config(image=image, text="")
                    self.camera_label.image = image
            except Exception as error:
                print("Camera processing error:", error)
                self.stop_camera()
                messagebox.showerror("Camera Error", str(error))

        self.refresh_dashboard()
        self.root.after(UI_REFRESH_MS, self.update_frame)

    def refresh_dashboard(self):
        self.cards["status"].config(text=self.driver_status)
        self.cards["eyes"].config(text=self.eye_status)
        self.cards["head"].config(text=self.head_status)
        self.cards["alerts"].config(text=str(self.total_alerts))
        self.count_label.config(
            text=(
                f"EYE: {self.alert_counts['Eye Closure']} | "
                f"HEAD: {self.alert_counts['Head Movement']} | "
                f"FACE: {self.alert_counts['Face Not Detected']}"
            )
        )

    def close(self):
        self.stop_camera()
        try:
            pygame.mixer.quit()
        except Exception:
            pass
        self.root.destroy()

# =========================================================
# 4. RUN THE APPLICATION
# =========================================================

if __name__ == "__main__":
    window = tk.Tk()
    app = DriverSafetyApp(window)
    window.mainloop()
