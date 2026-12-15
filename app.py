import cv2
import mediapipe as mp
import tkinter as tk
from tkinter import messagebox
import pygame
import os
import csv
import time
import math
import threading
import queue
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from PIL import Image, ImageTk
from datetime import datetime


# ==================================================
# 1. PROJECT SETTINGS
# ==================================================

CAMERA_INDEX = 0

EYE_LIMIT = 2.5
HEAD_LIMIT = 3.5

# Ignore ordinary head movements unless they are large and sustained.
HEAD_DOWN_THRESHOLD = 0.18
HEAD_TURN_THRESHOLD = 0.28
HEAD_TILT_THRESHOLD = 30.0
HEAD_TURN_LIMIT = 4.0

YAWN_LIMIT = 1.5
NO_FACE_LIMIT = 4.0

ALERT_GAP = 3.0
NORMAL_TIME = 2.0
CALIBRATION_TIME = 2.0

OPEN_EYE_CALIBRATION_TIME = 2.0
CLOSED_EYE_CALIBRATION_TIME = 1.5

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

FRAME_DELAY = 30

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ALARM_FILE = os.path.join(
    BASE_DIR, "assets", "sounds", "alarm.wav"
)

LOG_FILE = os.path.join(BASE_DIR, "alert_history.csv")


# ==================================================
# 2. MEDIAPIPE LANDMARKS
# ==================================================

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

LEFT_CORNER = 33
RIGHT_CORNER = 263

NOSE = 1
CHIN = 152

LEFT_EYE_CENTER = 159
RIGHT_EYE_CENTER = 386

MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def distance(p1, p2):

    return math.sqrt(
        (p1[0] - p2[0]) ** 2
        + (p1[1] - p2[1]) ** 2
    )


def get_point(landmarks, index, width, height):

    point = landmarks[index]

    return (
        int(point.x * width),
        int(point.y * height)
    )


def eye_ratio(landmarks, eye_points, width, height):

    points = [
        get_point(landmarks, i, width, height)
        for i in eye_points
    ]

    vertical1 = distance(points[1], points[5])
    vertical2 = distance(points[2], points[4])

    horizontal = distance(points[0], points[3])

    if horizontal == 0:
        return 0

    return (
        vertical1 + vertical2
    ) / (2 * horizontal)


def mouth_ratio(landmarks, width, height):

    top = get_point(
        landmarks, MOUTH_TOP, width, height
    )

    bottom = get_point(
        landmarks, MOUTH_BOTTOM, width, height
    )

    left = get_point(
        landmarks, MOUTH_LEFT, width, height
    )

    right = get_point(
        landmarks, MOUTH_RIGHT, width, height
    )

    vertical = distance(top, bottom)
    horizontal = distance(left, right)

    if horizontal == 0:
        return 0

    return vertical / horizontal


def get_head_measurements(landmarks, width, height):

    left_eye = get_point(
        landmarks, LEFT_EYE_CENTER, width, height
    )

    right_eye = get_point(
        landmarks, RIGHT_EYE_CENTER, width, height
    )

    nose = get_point(
        landmarks, NOSE, width, height
    )

    chin = get_point(
        landmarks, CHIN, width, height
    )

    left_corner = get_point(
        landmarks, LEFT_CORNER, width, height
    )

    right_corner = get_point(
        landmarks, RIGHT_CORNER, width, height
    )

    eye_center_x = (
        left_eye[0] + right_eye[0]
    ) / 2

    eye_center_y = (
        left_eye[1] + right_eye[1]
    ) / 2

    face_height = distance(
        (eye_center_x, eye_center_y),
        chin
    )

    eye_width = distance(
        left_corner,
        right_corner
    )

    if face_height == 0 or eye_width == 0:
        return None

    pitch_value = (
        nose[1] - eye_center_y
    ) / face_height

    yaw_value = (
        nose[0] - eye_center_x
    ) / eye_width

    roll_value = math.degrees(
        math.atan2(
            right_corner[1] - left_corner[1],
            right_corner[0] - left_corner[0]
        )
    )

    return pitch_value, yaw_value, roll_value


# ==================================================
# 4. CAR BACKGROUND
# ==================================================

CAR_BACKGROUND_FILE = os.path.join(
    BASE_DIR, "assets", "car_background.jpg"
)


def create_car_background(width, height):

    # Load the realistic car-interior photo.
    background = cv2.imread(CAR_BACKGROUND_FILE)

    if background is not None:

        return cv2.resize(
            background,
            (width, height),
            interpolation=cv2.INTER_AREA
        )

    # Keep the original background as a fallback
    # if the photo is missing.
    background = np.zeros(
        (height, width, 3),
        dtype="uint8"
    )

    background[:] = (55, 65, 72)

    # Windshield
    cv2.rectangle(
        background,
        (55, 25),
        (width - 55, int(height * 0.68)),
        (105, 135, 150),
        -1
    )

    cv2.rectangle(
        background,
        (70, 40),
        (width - 70, int(height * 0.62)),
        (145, 165, 170),
        -1
    )

    # Outside scenery
    cv2.rectangle(
        background,
        (75, int(height * 0.42)),
        (width - 75, int(height * 0.61)),
        (75, 115, 92),
        -1
    )

    cv2.line(
        background,
        (75, int(height * 0.48)),
        (width - 75, int(height * 0.48)),
        (190, 195, 175),
        3
    )

    # Roof
    cv2.rectangle(
        background,
        (0, 0),
        (width, 35),
        (25, 31, 38),
        -1
    )

    # Side pillars
    cv2.fillPoly(
        background,
        [np.array([
            [0, 0],
            [75, 0],
            [145, int(height * 0.70)],
            [0, int(height * 0.72)]
        ])],
        (28, 34, 42)
    )

    cv2.fillPoly(
        background,
        [np.array([
            [width, 0],
            [width - 75, 0],
            [width - 145, int(height * 0.70)],
            [width, int(height * 0.72)]
        ])],
        (28, 34, 42)
    )

    # Dashboard
    cv2.fillPoly(
        background,
        [np.array([
            [0, int(height * 0.68)],
            [width, int(height * 0.68)],
            [width, height],
            [0, height]
        ])],
        (30, 35, 42)
    )

    # Steering wheel
    cv2.ellipse(
        background,
        (width // 2, int(height * 0.91)),
        (105, 105),
        0, 0, 360,
        (18, 22, 27),
        18
    )

    cv2.ellipse(
        background,
        (width // 2, int(height * 0.91)),
        (35, 35),
        0, 0, 360,
        (65, 72, 78),
        -1
    )

    cv2.rectangle(
        background,
        (width // 2 - 55, int(height * 0.72)),
        (width // 2 + 55, int(height * 0.76)),
        (65, 75, 82),
        -1
    )

    return background


# ==================================================
# 5. MAIN APPLICATION
# ==================================================

class App:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "SMART DRIVER SAFETY SYSTEM"
        )

        self.root.geometry("1250x780")
        self.root.minsize(1100, 700)

        self.root.configure(
            bg="#101820"
        )

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

        # Camera
        self.cap = None
        self.camera_running = False
        self.camera_thread = None

        self.camera_lock = threading.Lock()

        self.frame_queue = queue.Queue(maxsize=1)
        self.event_queue = queue.Queue()

        # Sound
        self.last_alarm = 0
        self.active_conditions = set()
        self.alarm_was_active = False

        # Count alerts by type
        self.alert_counts = {
            "Eye Closure": 0,
            "Head Movement": 0,
            "Yawning": 0,
            "Face Not Detected": 0
        }
        self.alarm_sound = None
        self.alarm_channel = None
        self.alarm_queue = queue.Queue()
        self.alarm_check_scheduled = False

        # Counters
        self.total_alerts = 0
        self.yawn_count = 0

        # Detection timers
        self.eye_start = None
        self.head_start = None
        self.tilt_start = None
        self.yawn_start = None
        self.no_face_start = None

        # Alert control
        self.alerted_events = set()
        self.normal_start = {}

        # Yawn control
        self.yawn_counted = False

        # Head calibration
        self.calibration_start = None
        self.calibration_samples = []

        self.baseline_pitch = None
        self.baseline_yaw = None
        self.baseline_roll = None

        self.calibrated = False

        # Eye calibration
        self.eye_threshold = 0.18
        self.eye_model = None

        self.eye_samples = []
        self.eye_closed_samples = []

        # Smoothed eye measurements
        self.eye_value = 0
        self.eye_value_history = []

        self.eye_calibration_stage = "OPEN"
        self.eye_stage_start = None
        self.eye_calibrated = False

        # Car mode
        self.car_mode = False

        # Current values
        self.eye_display = "NORMAL"
        self.head_value = "NORMAL"
        self.driver_status = "READY"

        self.last_event = "No alerts yet"

        # Sound initialization: load the alarm once, then replay it when needed.
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()

            if os.path.isfile(ALARM_FILE):
                self.alarm_sound = pygame.mixer.Sound(ALARM_FILE)
                # Use one dedicated channel so alarm sounds never overlap.
                self.alarm_channel = pygame.mixer.Channel(0)
            else:
                print("Warning: alarm file was not found:", ALARM_FILE)
        except Exception as error:
            self.alarm_sound = None
            print("Warning: sound system could not be initialized:", error)

        # Create interface
        self.create_interface()

        self.root.after(
            FRAME_DELAY,
            self.update_interface
        )
            # ==================================================
    # 6. INTERFACE DESIGN
    # ==================================================

    def create_interface(self):

        header = tk.Frame(
            self.root,
            bg="#172B3A",
            height=85
        )

        header.pack(fill="x")
        header.pack_propagate(False)

        title = tk.Label(
            header,
            text="SMART DRIVER SAFETY SYSTEM",
            font=("Arial", 22, "bold"),
            fg="#00D9FF",
            bg="#172B3A"
        )

        title.pack(pady=(10, 0))

        subtitle = tk.Label(
            header,
            text="REAL-TIME DRIVER MONITORING",
            font=("Arial", 10),
            fg="#B0BEC5",
            bg="#172B3A"
        )

        subtitle.pack()

        # Main area
        main = tk.Frame(
            self.root,
            bg="#101820"
        )

        main.pack(
            fill="both",
            expand=True,
            padx=12,
            pady=12
        )

        # Camera side
        left = tk.Frame(
            main,
            bg="#172B3A",
            width=700
        )

        left.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(0, 10)
        )

        left.pack_propagate(False)

        camera_title = tk.Label(
            left,
            text="LIVE CAMERA",
            font=("Arial", 15, "bold"),
            fg="#00D9FF",
            bg="#172B3A"
        )

        camera_title.pack(pady=12)

        self.camera_label = tk.Label(
            left,
            text="CAMERA IS NOT RUNNING",
            font=("Arial", 16, "bold"),
            fg="#78909C",
            bg="#0B1117"
        )

        self.camera_label.pack(
            padx=12,
            pady=8,
            fill="both",
            expand=True
        )

        self.camera_status_label = tk.Label(
            left,
            text="CAMERA STATUS: STOPPED",
            font=("Arial", 11, "bold"),
            fg="#FF5252",
            bg="#172B3A"
        )

        self.camera_status_label.pack(pady=10)

        # Dashboard side
        right = tk.Frame(
            main,
            bg="#101820",
            width=390
        )

        right.pack(
            side="right",
            fill="y"
        )

        right.pack_propagate(False)

        dashboard_title = tk.Label(
            right,
            text="DRIVER DASHBOARD",
            font=("Arial", 16, "bold"),
            fg="#00D9FF",
            bg="#101820"
        )

        dashboard_title.pack(pady=8)

        # Dashboard cards
        self.status_card = self.create_card(
            right,
            "DRIVER STATUS",
            "READY"
        )

        self.eye_card = self.create_card(
            right,
            "EYE CLOSURE",
            "NORMAL"
        )

        self.head_card = self.create_card(
            right,
            "HEAD POSITION",
            "NORMAL"
        )

        self.yawn_card = self.create_card(
            right,
            "YAWN COUNT",
            "0"
        )

        self.alert_card = self.create_card(
            right,
            "TOTAL ALERTS",
            "0"
        )

        self.alert_counts_label = tk.Label(
            right,
            text="EYE: 0 | HEAD: 0\\nYAWN: 0 | FACE: 0",
            font=("Arial", 9, "bold"),
            fg="#B0BEC5",
            bg="#172B3A",
            justify="center",
            pady=6
        )
        self.alert_counts_label.pack(fill="x", padx=10, pady=4)

        # Controls
        controls = tk.Label(
            right,
            text="CONTROL PANEL",
            font=("Arial", 14, "bold"),
            fg="#00D9FF",
            bg="#101820"
        )

        controls.pack(pady=(10, 6))

        self.start_button = self.create_button(
            right,
            "START MONITORING",
            "#00A86B",
            self.start_camera
        )

        self.stop_button = self.create_button(
            right,
            "STOP MONITORING",
            "#D32F2F",
            self.stop_camera
        )

        self.test_button = self.create_button(
            right,
            "TEST ALARM SOUND",
            "#1565C0",
            self.test_alarm
        )

        self.car_button = self.create_button(
            right,
            "CAR MODE OFF",
            "#455A64",
            self.toggle_car_mode
        )

        self.last_event_label = tk.Label(
            right,
            text="LAST EVENT: No alerts yet",
            font=("Arial", 9, "bold"),
            fg="#B0BEC5",
            bg="#101820",
            wraplength=350
        )

        self.last_event_label.pack(pady=8)

    # ==================================================
    # 7. DASHBOARD COMPONENTS
    # ==================================================

    def create_card(self, parent, title, value):

        card = tk.Frame(
            parent,
            bg="#172B3A",
            height=57
        )

        card.pack(
            fill="x",
            padx=10,
            pady=3
        )

        card.pack_propagate(False)

        title_label = tk.Label(
            card,
            text=title,
            font=("Arial", 9, "bold"),
            fg="#90A4AE",
            bg="#172B3A"
        )

        title_label.pack(pady=(5, 0))

        value_label = tk.Label(
            card,
            text=value,
            font=("Arial", 14, "bold"),
            fg="#00D9FF",
            bg="#172B3A"
        )

        value_label.pack()

        return value_label

    def create_button(self, parent, text, color, command):

        button = tk.Button(
            parent,
            text=text,
            font=("Arial", 10, "bold"),
            bg=color,
            fg="white",
            activebackground=color,
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            command=command,
            height=1
        )

        button.pack(
            fill="x",
            padx=10,
            pady=3
        )

        return button

    # ==================================================
    # 8. CAR MODE CONTROL
    # ==================================================

    def toggle_car_mode(self):

        self.car_mode = not self.car_mode

        if self.car_mode:

            self.car_button.config(
                text="CAR MODE ON",
                bg="#00A86B"
            )

        else:

            self.car_button.config(
                text="CAR MODE OFF",
                bg="#455A64"
            )

    # ==================================================
    # 9. START CAMERA
    # ==================================================

    def start_camera(self):

        if self.camera_running:
            return

        try:

            self.cap = cv2.VideoCapture(
                CAMERA_INDEX,
                cv2.CAP_DSHOW
            )

            if not self.cap.isOpened():

                self.cap.release()

                self.cap = cv2.VideoCapture(
                    CAMERA_INDEX
                )

            if not self.cap.isOpened():

                messagebox.showerror(
                    "Camera Error",
                    "Unable to open camera."
                )

                self.cap = None
                return

            self.cap.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                CAMERA_WIDTH
            )

            self.cap.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                CAMERA_HEIGHT
            )

            self.cap.set(
                cv2.CAP_PROP_FPS,
                20
            )

            self.cap.set(
                cv2.CAP_PROP_BUFFERSIZE,
                1
            )

            # Reset calibration
            self.calibrated = False

            self.calibration_samples = []
            self.calibration_start = None

            self.eye_samples = []
            self.eye_closed_samples = []

            self.eye_value_history = []
            self.eye_value = 0

            self.eye_threshold = 0.18
            self.eye_model = None

            self.eye_calibration_stage = "OPEN"
            self.eye_stage_start = None
            self.eye_calibrated = False

            self.baseline_pitch = None
            self.baseline_yaw = None
            self.baseline_roll = None

            # Reset timers
            self.eye_start = None
            self.head_start = None
            self.tilt_start = None
            self.yawn_start = None
            self.no_face_start = None

            self.yawn_counted = False
            self.yawn_count = 0

            self.alerted_events.clear()
            self.normal_start.clear()
            self.active_conditions.clear()
            self.alarm_was_active = False

            self.camera_running = True
            self.driver_status = "CALIBRATING"

            self.camera_status_label.config(
                text="CAMERA STATUS: RUNNING",
                fg="#00E676"
            )

            self.camera_thread = threading.Thread(
                target=self.camera_worker,
                daemon=True
            )

            self.camera_thread.start()

        except Exception as error:

            self.camera_running = False

            messagebox.showerror(
                "Camera Error",
                str(error)
            )

    # ==================================================
    # 10. CAMERA THREAD
    # ==================================================

    def camera_worker(self):

        try:

            with mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            ) as face_mesh:

                with mp.solutions.selfie_segmentation.SelfieSegmentation(
                    model_selection=1
                ) as selfie_segmentation:

                    while self.camera_running:

                        if self.cap is None:
                            break

                        success, frame = self.cap.read()

                        if not success:
                            time.sleep(0.03)
                            continue

                        frame = cv2.resize(
                            frame,
                            (CAMERA_WIDTH, CAMERA_HEIGHT)
                        )

                        frame = cv2.flip(frame, 1)

                        rgb_frame = cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2RGB
                        )

                        results = face_mesh.process(
                            rgb_frame
                        )

                        events = []

                        if results.multi_face_landmarks:

                            self.no_face_start = None
                            self.active_conditions.discard("no_face")
                            self.reset_event("no_face")

                            landmarks = (
                                results.multi_face_landmarks[0].landmark
                            )

                            self.detect_face(
                                frame,
                                landmarks,
                                events
                            )

                        else:

                            self.detect_no_face(events)

                        # Apply car background
                        if self.car_mode:

                            segmentation_results = (
                                selfie_segmentation.process(
                                    rgb_frame
                                )
                            )

                            frame = self.apply_car_background(
                                frame,
                                segmentation_results
                            )

                        for event in events:
                            self.event_queue.put(event)

                        with self.camera_lock:

                            if self.frame_queue.full():

                                try:
                                    self.frame_queue.get_nowait()

                                except queue.Empty:
                                    pass

                            self.frame_queue.put(frame)

                        time.sleep(0.01)

        except Exception as error:

            print(
                "Camera Thread Error:",
                error
            )

            self.event_queue.put(
                (
                    "CAMERA ERROR: " + str(error),
                    "camera_error"
                )
            )

        finally:

            self.camera_running = False

            if self.cap is not None:

                self.cap.release()
                self.cap = None

    # ==================================================
    # 11. APPLY CAR BACKGROUND
    # ==================================================

    def apply_car_background(
        self,
        frame,
        segmentation_results
    ):

        height, width, _ = frame.shape

        car_background = create_car_background(
            width,
            height
        )

        if car_background is None:
            return frame

        if (
            segmentation_results is None
            or segmentation_results.segmentation_mask is None
        ):
            return frame

        mask = segmentation_results.segmentation_mask

        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

        mask = np.clip(
            (mask - 0.15) / 0.70,
            0,
            1
        )

        mask = cv2.GaussianBlur(
            mask.astype(np.float32),
            (15, 15),
            0
        )

        mask = np.expand_dims(
            mask,
            axis=2
        )

        result = (
            frame.astype(np.float32) * mask
            +
            car_background.astype(np.float32) * (1 - mask)
        )

        return np.clip(
            result,
            0,
            255
        ).astype(np.uint8)
        # ==================================================
    # 12. EYE AND HEAD CALIBRATION
    # ==================================================

    def calibrate_eye(self, current_time):

        # OPEN EYES stage
        if self.eye_calibration_stage == "OPEN":

            if self.eye_stage_start is None:

                self.eye_stage_start = current_time
                self.eye_samples = []

            elapsed = (
                current_time - self.eye_stage_start
            )

            self.eye_samples.append(
                self.eye_value
            )

            self.driver_status = "OPEN EYES CALIBRATION"

            if elapsed >= OPEN_EYE_CALIBRATION_TIME:

                if len(self.eye_samples) < 5:

                    self.eye_stage_start = current_time
                    self.eye_samples = []
                    return

                self.eye_calibration_stage = "CLOSED"
                self.eye_stage_start = current_time
                self.eye_closed_samples = []

                print("Open-eye calibration completed.")
                print("Please close your eyes.")

        # CLOSE EYES stage
        elif self.eye_calibration_stage == "CLOSED":

            if self.eye_stage_start is None:

                self.eye_stage_start = current_time

            elapsed = (
                current_time - self.eye_stage_start
            )

            self.eye_closed_samples.append(
                self.eye_value
            )

            self.driver_status = "CLOSE EYES CALIBRATION"

            if elapsed >= CLOSED_EYE_CALIBRATION_TIME:

                if len(self.eye_closed_samples) < 5:

                    self.eye_stage_start = current_time
                    self.eye_closed_samples = []
                    return

                open_average = sum(
                    self.eye_samples
                ) / len(self.eye_samples)

                closed_average = sum(
                    self.eye_closed_samples
                ) / len(self.eye_closed_samples)

                print(
                    "Open EAR:",
                    round(open_average, 3)
                )

                print(
                    "Closed EAR:",
                    round(closed_average, 3)
                )

                if open_average <= closed_average:

                    self.eye_calibration_stage = "OPEN"
                    self.eye_stage_start = current_time

                    self.eye_samples = []
                    self.eye_closed_samples = []

                    self.driver_status = "RETRY CALIBRATION"

                    print(
                        "Calibration failed. Please try again."
                    )

                    return

                difference = (
                    open_average - closed_average
                )

                if difference < 0.025:

                    self.eye_calibration_stage = "OPEN"
                    self.eye_stage_start = current_time

                    self.eye_samples = []
                    self.eye_closed_samples = []

                    self.driver_status = "RETRY CALIBRATION"

                    print(
                        "Eye difference is too small. Retry."
                    )

                    return

                # Train a small Decision Tree using personal eye calibration data.
                eye_data = self.eye_samples + self.eye_closed_samples
                eye_labels = (
                    [0] * len(self.eye_samples)
                    + [1] * len(self.eye_closed_samples)
                )
                self.eye_model = DecisionTreeClassifier(max_depth=1, random_state=42)
                self.eye_model.fit(
                    [[value] for value in eye_data],
                    eye_labels
                )

                # Keep the threshold value for displaying it on the camera.
                self.eye_threshold = (
                    open_average + closed_average
                ) / 2

                self.eye_calibrated = True
                self.eye_calibration_stage = "DONE"

                self.eye_stage_start = None

                # Clear old eye readings
                self.eye_value_history = []
                self.eye_start = None

                print(
                    "Personal eye threshold:",
                    round(self.eye_threshold, 3)
                )

                self.driver_status = "EYE CALIBRATION DONE"

    # ==================================================
    # HEAD CALIBRATION
    # ==================================================

    def calibrate_head(self, measurements, current_time):

        pitch, yaw, roll = measurements

        if self.calibration_start is None:

            self.calibration_start = current_time
            self.calibration_samples = []

        self.calibration_samples.append(
            (pitch, yaw, roll)
        )

        elapsed = (
            current_time - self.calibration_start
        )

        self.driver_status = "CALIBRATING HEAD"

        if elapsed >= CALIBRATION_TIME:

            if len(self.calibration_samples) >= 5:

                self.baseline_pitch = sum(
                    item[0] for item in self.calibration_samples
                ) / len(self.calibration_samples)

                self.baseline_yaw = sum(
                    item[1] for item in self.calibration_samples
                ) / len(self.calibration_samples)

                self.baseline_roll = sum(
                    item[2] for item in self.calibration_samples
                ) / len(self.calibration_samples)

                self.calibrated = True
                self.driver_status = "MONITORING"

                print("Head calibration completed.")

    # ==================================================
    # 13. FACE DETECTION
    # ==================================================

    def detect_face(self, frame, landmarks, events):

        height, width, _ = frame.shape

        current_time = time.time()

        # ----------------------------------------------
        # HEAD MEASUREMENTS
        # ----------------------------------------------

        measurements = get_head_measurements(
            landmarks,
            width,
            height
        )

        looking_down = False

        if (
            measurements is not None
            and self.calibrated
        ):

            pitch, yaw, roll = measurements

            pitch_change = (
                pitch - self.baseline_pitch
            )

            # Detect looking down without immediately
            # treating it as sleepiness.
            if pitch_change > HEAD_DOWN_THRESHOLD:

                looking_down = True

        # ----------------------------------------------
        # EYE DETECTION
        # ----------------------------------------------

        left_eye = eye_ratio(
            landmarks,
            LEFT_EYE,
            width,
            height
        )

        right_eye = eye_ratio(
            landmarks,
            RIGHT_EYE,
            width,
            height
        )

        raw_eye_value = (
            left_eye + right_eye
        ) / 2

        # Smooth eye measurements to reduce sudden changes.
        self.eye_value_history.append(
            raw_eye_value
        )

        if len(self.eye_value_history) > 5:

            self.eye_value_history.pop(0)

        self.eye_value = sum(
            self.eye_value_history
        ) / len(self.eye_value_history)

        # Eye calibration
        if not self.eye_calibrated:

            self.calibrate_eye(
                current_time
            )

            self.eye_display = (
                "CALIBRATING: " + self.eye_calibration_stage
            )

        else:

            # Decision Tree predicts whether the eyes are closed (1) or open (0).
            eyes_closed = self.eye_model.predict([[self.eye_value]])[0] == 1

            if eyes_closed:

                self.active_conditions.add("eye")

                if self.eye_start is None:
                    self.eye_start = current_time

                eye_duration = current_time - self.eye_start

                self.eye_display = (
                    f"CLOSED: {eye_duration:.1f} sec"
                )

                if eye_duration >= EYE_LIMIT:
                    events.append(("EYE CLOSURE", "eye"))

            else:

                self.active_conditions.discard("eye")
                self.eye_start = None
                self.eye_display = "NORMAL"
                self.reset_event("eye")

        # Display EAR values
        cv2.putText(
            frame,
            f"EAR: {self.eye_value:.3f}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"LIMIT: {self.eye_threshold:.3f}",
            (15, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        # ----------------------------------------------
        # YAWN DETECTION
        # ----------------------------------------------

        mouth_value = mouth_ratio(
            landmarks,
            width,
            height
        )

        if mouth_value > 0.55:

            self.active_conditions.add("yawn")

            if self.yawn_start is None:
                self.yawn_start = current_time

            yawn_duration = (
                current_time - self.yawn_start
            )

            if (
                yawn_duration >= YAWN_LIMIT
                and not self.yawn_counted
            ):

                self.yawn_counted = True
                self.yawn_count += 1

                print(
                    "Yawn Count:",
                    self.yawn_count
                )

                # Sound alert after every 3 yawns
                if self.yawn_count % 3 == 0:

                    events.append(
                        (
                            f"YAWN ALERT: {self.yawn_count} YAWNS",
                            f"yawn_{self.yawn_count}"
                        )
                    )

        else:

            self.active_conditions.discard("yawn")
            self.yawn_start = None
            self.yawn_counted = False

        # ----------------------------------------------
        # HEAD POSITION DETECTION
        # ----------------------------------------------

        if measurements is not None:

            if not self.eye_calibrated:

                pass

            elif not self.calibrated:

                self.calibrate_head(
                    measurements,
                    current_time
                )

            else:

                pitch, yaw, roll = measurements

                pitch_change = (
                    pitch - self.baseline_pitch
                )

                yaw_change = (
                    yaw - self.baseline_yaw
                )

                roll_change = (
                    roll - self.baseline_roll
                )

                # --------------------------------------
                # HEAD DOWN
                # --------------------------------------

                if pitch_change > HEAD_DOWN_THRESHOLD:

                    self.active_conditions.add("head")

                    if self.head_start is None:
                        self.head_start = current_time

                    head_duration = (
                        current_time - self.head_start
                    )

                    if head_duration >= HEAD_LIMIT:

                        self.head_value = "HEAD DOWN"

                        events.append(
                            ("HEAD DOWN", "head")
                        )

                else:

                    self.active_conditions.discard("head")
                    self.head_start = None
                    self.reset_event("head")

                # --------------------------------------
                # HEAD TURN
                # --------------------------------------

                if abs(yaw_change) > HEAD_TURN_THRESHOLD:

                    self.active_conditions.add("tilt")

                    if self.tilt_start is None:
                        self.tilt_start = current_time

                    turn_duration = (
                        current_time - self.tilt_start
                    )

                    if turn_duration >= HEAD_TURN_LIMIT:

                        if yaw_change > 0:

                            self.head_value = "TURNED RIGHT"

                        else:

                            self.head_value = "TURNED LEFT"

                        events.append(
                            ("HEAD TURN", "tilt")
                        )

                # --------------------------------------
                # HEAD TILT
                # --------------------------------------

                elif abs(roll_change) > HEAD_TILT_THRESHOLD:

                    self.active_conditions.add("tilt")

                    if self.tilt_start is None:
                        self.tilt_start = current_time

                    tilt_duration = (
                        current_time - self.tilt_start
                    )

                    if tilt_duration >= HEAD_TURN_LIMIT:

                        self.head_value = "HEAD TILTED"

                        events.append(
                            ("HEAD TILT", "tilt")
                        )

                else:

                    self.active_conditions.discard("tilt")
                    self.tilt_start = None
                    self.reset_event("tilt")

                    if self.head_start is None:
                        self.head_value = "NORMAL"

        # ----------------------------------------------
        # DRAW LANDMARKS
        # ----------------------------------------------

        for point in landmarks:

            x = int(point.x * width)
            y = int(point.y * height)

            cv2.circle(
                frame,
                (x, y),
                1,
                (0, 255, 255),
                -1
            )

        # ----------------------------------------------
        # DISPLAY STATUS
        # ----------------------------------------------

        if not self.eye_calibrated:

            if self.eye_calibration_stage == "OPEN":

                message = "CALIBRATION: KEEP EYES OPEN"

            else:

                message = "CALIBRATION: CLOSE EYES"

            color = (0, 200, 255)

        elif not self.calibrated:

            message = "CALIBRATING HEAD POSITION"
            color = (0, 200, 255)

        else:

            message = "MONITORING"
            color = (0, 255, 0)

        cv2.putText(
            frame,
            message,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        cv2.putText(
            frame,
            f"YAWNS: {self.yawn_count}",
            (15, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )
            # ==================================================
    # 14. NO FACE DETECTION
    # ==================================================

    def detect_no_face(self, events):

        current_time = time.time()

        if self.no_face_start is None:
            self.no_face_start = current_time

        duration = (
            current_time - self.no_face_start
        )

        self.driver_status = "NO FACE"

        if duration >= NO_FACE_LIMIT:

            self.active_conditions.add("no_face")

            events.append(
                ("FACE NOT DETECTED", "no_face")
            )

    # ==================================================
    # 15. ALERT RESET
    # ==================================================

    def reset_event(self, event_key):

        if event_key not in self.alerted_events:
            return

        if event_key not in self.normal_start:

            self.normal_start[event_key] = time.time()

        normal_duration = (
            time.time()
            - self.normal_start[event_key]
        )

        if normal_duration >= NORMAL_TIME:

            self.alerted_events.discard(
                event_key
            )

            self.normal_start.pop(
                event_key,
                None
            )

    # ==================================================
    # 16. ALERT SYSTEM
    # ==================================================

    def alert_event(self, event, event_key):

        # Do not repeat the same alert continuously while the same
        # condition is still active. A new detected event can alert again.
        if event_key in self.alerted_events:
            return

        self.alerted_events.add(event_key)

        self.last_alarm = time.time()
        self.total_alerts += 1
        self.last_event = event

        # Update the counter for this alert type.
        if event_key == "eye":
            self.alert_counts["Eye Closure"] += 1
        elif event_key == "head" or event_key == "tilt":
            self.alert_counts["Head Movement"] += 1
        elif event_key.startswith("yawn_"):
            self.alert_counts["Yawning"] += 1
        elif event_key == "no_face":
            self.alert_counts["Face Not Detected"] += 1

        # A new alert restarts the alarm from the beginning.
        self.alarm_was_active = True
        self.play_alarm()

        self.save_alert(event)

        self.last_event_label.config(
            text="LAST EVENT: " + event
        )

    # ==================================================
    # 17. SOUND SYSTEM
    # ==================================================

    def play_alarm(self):

        if self.alarm_sound is None or self.alarm_channel is None:
            try:
                self.root.bell()
            except Exception:
                pass
            return

        try:
            # Stop the previous sound and restart from the beginning.
            self.alarm_channel.stop()
            self.alarm_channel.play(self.alarm_sound)

        except Exception as error:
            print("Alarm playback error:", error)

    def test_alarm(self):

        self.play_alarm()

    def save_alert(self, event):

        file_exists = os.path.exists(
            LOG_FILE
        )

        try:

            with open(
                LOG_FILE,
                "a",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.writer(file)

                if not file_exists:

                    writer.writerow([
                        "Date",
                        "Time",
                        "Alert"
                    ])

                now = datetime.now()

                writer.writerow([
                    now.strftime("%Y-%m-%d"),
                    now.strftime("%H:%M:%S"),
                    event
                ])

        except Exception as error:

            print(
                "CSV Error:",
                error
            )
           # ==================================================
    # 19. STOP CAMERA
    # ==================================================

    def stop_camera(self):

        self.camera_running = False

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        try:
            if self.alarm_channel is not None:
                self.alarm_channel.stop()
        except Exception:
            pass

        self.active_conditions.clear()
        self.alarm_was_active = False
        self.driver_status = "STOPPED"

        self.camera_status_label.config(
            text="CAMERA STATUS: STOPPED",
            fg="#FF5252"
        )

        self.camera_label.config(
            image="",
            text="CAMERA IS NOT RUNNING",
            fg="#78909C"
        )

        self.camera_label.image = None

        self.eye_start = None
        self.head_start = None
        self.tilt_start = None
        self.yawn_start = None
        self.no_face_start = None

        self.calibrated = False
        self.eye_calibrated = False

        self.eye_calibration_stage = "OPEN"
        self.eye_stage_start = None

        self.eye_value_history = []

    # ==================================================
    # 20. UPDATE INTERFACE
    # ==================================================

    def update_interface(self):

        if self.camera_running:

            frame = None

            with self.camera_lock:

                if not self.frame_queue.empty():

                    try:
                        frame = self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass

            if frame is not None:

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(rgb)

                photo = ImageTk.PhotoImage(image)

                self.camera_label.config(
                    image=photo,
                    text=""
                )

                self.camera_label.image = photo

        while not self.event_queue.empty():

            try:

                event, event_key = self.event_queue.get_nowait()

                if event_key == "camera_error":

                    self.driver_status = "CAMERA ERROR"

                    self.camera_status_label.config(
                        text="CAMERA STATUS: ERROR",
                        fg="#FF5252"
                    )

                else:

                    self.alert_event(event, event_key)

            except queue.Empty:
                break

        # Stop the alarm automatically when all active warning
        # conditions have returned to normal.
        if self.active_conditions:
            self.alarm_was_active = True
        elif self.alarm_was_active:
            try:
                if self.alarm_channel is not None:
                    self.alarm_channel.stop()
            except Exception:
                pass
            self.alarm_was_active = False

        self.alert_counts_label.config(
            text=(
                f"EYE: {self.alert_counts['Eye Closure']} | "
                f"HEAD: {self.alert_counts['Head Movement']}\\n"
                f"YAWN: {self.alert_counts['Yawning']} | "
                f"FACE: {self.alert_counts['Face Not Detected']}"
            )
        )

        self.status_card.config(
            text=self.driver_status
        )

        self.eye_card.config(
            text=self.eye_display
        )

        self.head_card.config(
            text=self.head_value
        )

        self.yawn_card.config(
            text=str(self.yawn_count)
        )

        self.alert_card.config(
            text=str(self.total_alerts)
        )

        self.root.after(
            FRAME_DELAY,
            self.update_interface
        )

    # ==================================================
    # 21. CLOSE APPLICATION
    # ==================================================

    def close_application(self):

        self.stop_camera()

        try:
            pygame.mixer.quit()
        except Exception:
            pass

        self.root.destroy()


# ==================================================
# 22. RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = App(root)

    root.mainloop()     