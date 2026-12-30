"""Run with START.bat. Follow start_camera -> process_camera -> monitor."""
import csv
import time
from datetime import datetime
import tkinter as tk
from tkinter import messagebox, simpledialog

import cv2
import numpy as np
import mediapipe as mp
import pygame
from PIL import Image, ImageTk

from learning import ROOT, ORIGINAL, NEW, train, save_session
from collection import Session
from vision import get_eye_value
from dashboard import Dashboard

CAMERA_SIZE = (640, 480)
EYE_ALERT_SECONDS = 2.5
NO_FACE_SECONDS = 4.0
SOUNDS = ROOT / "assets" / "sounds"


class DriverSafetyApp(Dashboard):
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

        with Image.open(ROOT / "assets" / "car_background.jpg") as photo:
            image = cv2.cvtColor(np.array(photo.convert("RGB")), cv2.COLOR_RGB2BGR)
        self.car_background = cv2.resize(image, CAMERA_SIZE)
        self.build_interface()
        if not any(ORIGINAL.glob("*.csv")):
            self.source.set("New")
        self.reset_state()
        self.setup_sound()
        self.root.after(30, self.update_frame)

    def reset_state(self):
        self.session = None
        self.eye_model = None
        self.model_name = "READY"
        self.driver_status = "READY"
        self.eye_status = "NORMAL"
        self.eye_count = self.face_count = 0
        self.condition = None
        self.alarmed = False
        self.last_frame = None
        self.last_event_label.config(text="LAST EVENT: No alerts yet")

    # 1. Separate collection prompts from the monitoring alarm.
    def setup_sound(self):
        self.sounds = {}
        try:
            pygame.mixer.init()
            self.sounds = {name: pygame.mixer.Sound(str(SOUNDS / (name + ".wav")))
                           for name in ("open", "close", "alarm")}
        except Exception as error:
            messagebox.showwarning("Audio unavailable", str(error))

    def cue(self, label):
        sound = self.sounds["close" if label else "open"]
        pygame.mixer.Channel(1).play(sound)

    def prepare_collection(self):
        code = simpledialog.askstring("Member ID", "Enter participant ID (P01 or P02)")
        if code is None:
            return False
        self.person = code.strip().upper()
        if self.person not in ("P01", "P02"):
            messagebox.showerror("ID", "Enter P01 or P02.")
            return False
        if not self.sounds:
            messagebox.showerror("Audio", "Check speakers and restart the program.")
            return False
        self.cue(0)
        return messagebox.askyesno("Sound check | Stationary demo only",
            "Did you hear TWO high beeps? They mean OPEN.\n"
            "ONE low beep means CLOSE. Wait for the next double beep.\n"
            "5 rounds. Choose No if muted. Never use while driving.")

    # 2. Keep the initial dataset and new sessions separate.
    def selected_folder(self):
        return ORIGINAL if self.source.get() == "Original" else NEW

    def show_results(self):
        if self.session:
            return
        try:
            if self.camera_running:
                report = self.report
            else:
                reports = []
                self.model_name = "NO DATA"
                for folder in (ORIGINAL, NEW):
                    if any(folder.glob("*.csv")):
                        _, winner, summary = train(folder)
                        reports.append(summary)
                        if folder == self.selected_folder():
                            self.model_name = winner
                report = "\n\n".join(reports) or "Click COLLECT DATA, then choose New."
            messagebox.showinfo("Model comparison", report)
        except Exception as error:
            messagebox.showerror("Data error", str(error))

    def collect(self, now):
        session = self.session
        action = session.add(self.eye_value, now, self.cue)
        instruction = "CLOSE EYES" if session.label else "OPEN EYES"
        self.driver_status = f"{session.round}/5  {instruction}"
        count = len(session.closed if session.label else session.opened)
        self.eye_status = "GET READY" if action == "wait" else f"Samples: {count}/12"
        if action == "retry":
            self.driver_status = "OPEN EYES"
            messagebox.showinfo("Retry", "Open your eyes. Repeat the current round.")
        if action == "done":
            path = save_session(self.person, session.rows)
            self.stop_camera()
            messagebox.showinfo("Saved", f"120 samples saved in new_data\n{path.name}\n"
                                "Use RESULTS to compare. Select New to monitor with new data.")

    # 3. Monitoring: one prediction per valid frame. Never fit on live frames.
    def monitor(self, now, ear):
        if ear is None:
            condition = "FACE NOT DETECTED"
            self.driver_status, self.eye_status = "NO FACE", "UNKNOWN"
            delay = NO_FACE_SECONDS
        else:
            closed = self.eye_model.predict([[ear]])[0] == 1
            condition = "EYE CLOSURE" if closed else None
            self.driver_status, self.eye_status = "MONITORING", "OPEN"
            delay = EYE_ALERT_SECONDS

        # A change ends the previous observation and resets its timer.
        if condition != self.condition:
            self.stop_alarm()
            self.condition = condition
            self.started = now
            self.alarmed = False
        if condition is None:
            return
        elapsed = now - self.started
        if condition == "EYE CLOSURE":
            self.eye_status = f"CLOSED: {elapsed:.1f} sec"
        if elapsed >= delay and not self.alarmed:
            self.raise_alert(condition)

    def raise_alert(self, event):
        self.alarmed = True
        if event == "EYE CLOSURE":
            self.eye_count += 1
        else:
            self.face_count += 1
        if self.sounds:
            pygame.mixer.Channel(0).play(self.sounds["alarm"])
        else:
            self.root.bell()
        self.last_event_label.config(text="LAST EVENT: " + event)
        with (ROOT / "alert_history.csv").open("a", newline="") as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(["Date", "Time", "Alert"])
            now = datetime.now()
            writer.writerow([now.date(), now.strftime("%H:%M:%S"), event])

    def stop_alarm(self):
        if self.sounds:
            pygame.mixer.Channel(0).stop()

    # 4. Camera lifecycle and routing.
    def start_camera(self, collect=False):
        if self.camera_running:
            messagebox.showinfo("Camera", "Click STOP MONITORING first.")
            return
        self.reset_state()
        try:
            if collect:
                if not self.prepare_collection():
                    return
                self.session = Session()
                self.model_name = "COLLECTING"
            else:
                self.eye_model, name, self.report = train(self.selected_folder())
                self.model_name = f"{name} | {self.source.get()}"
            self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.camera.isOpened():
                self.camera.release()
                self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                raise RuntimeError("Unable to open camera.")
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)
            self.segmenter = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
            self.camera_running = True
            self.menu.config(state="disabled")
            self.model_label.config(state="disabled" if collect else "normal")
            self.camera_status.config(text="CAMERA STATUS: RUNNING", fg="#00E676")
        except Exception as error:
            self.stop_camera()
            messagebox.showerror("Start error", str(error))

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
        self.session = None
        self.driver_status, self.eye_status = "STOPPED", "—"
        self.menu.config(state="normal")
        self.model_label.config(state="normal")
        self.camera_status.config(text="CAMERA STATUS: STOPPED", fg="#FF5252")
        self.camera_label.config(image="", text="CAMERA IS NOT RUNNING")
        self.camera_label.image = None

    def process_camera(self):
        success, frame = self.camera.read()
        if not success:
            raise RuntimeError("Camera disconnected. Check it and restart monitoring.")
        frame = cv2.flip(cv2.resize(frame, CAMERA_SIZE), 1)
        result = self.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        now = time.monotonic()
        if self.last_frame is not None and now - self.last_frame > 1:
            self.condition = None
            self.stop_alarm()
            if self.session:
                self.session.reset_round()
        self.last_frame = now
        landmarks = result.multi_face_landmarks[0].landmark if result.multi_face_landmarks else None
        ear = get_eye_value(landmarks, *CAMERA_SIZE) if landmarks else None
        self.eye_value = ear
        if self.session:
            if ear is None:
                if self.session.label == 1:
                    self.cue(0)
                self.session.reset_round()
                self.driver_status, self.eye_status = "FACE LOST", "OPEN EYES"
            else:
                self.collect(now)
                if not self.camera_running:
                    return None
        else:
            self.monitor(now, ear)

        if self.car_mode:
            frame = self.add_car_background(frame)
        if ear is not None:
            self.draw_overlay(frame, landmarks)
        return frame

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
        self.root.after(30, self.update_frame)

    def close(self):
        self.stop_camera()
        try:
            pygame.mixer.quit()
        except Exception:
            pass
        self.root.destroy()

# =========================================================
# RUN THE APPLICATION
# =========================================================

if __name__ == "__main__":
    window = tk.Tk()
    app = DriverSafetyApp(window)
    window.mainloop()
