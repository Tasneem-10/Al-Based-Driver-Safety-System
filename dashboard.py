"""Window layout and visual effects. No training or prediction here."""
import tkinter as tk
import cv2
import numpy as np


class Dashboard:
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
        self.camera_status.pack(pady=5)
        tk.Button(header, text="COLLECT DATA", command=lambda: self.start_camera(True),
                  bg="#00E5A0").place(relx=0.02, rely=0.5, anchor="w")
        self.model_label = tk.Button(header, text="RESULTS", command=self.show_results, bg="#00D9FF")
        self.model_label.place(relx=0.98, rely=0.5, anchor="e")

        self.source = tk.StringVar(value="Original")
        self.menu = tk.OptionMenu(header, self.source, "Original", "New")
        self.menu.config(bg="#172B3A", fg="white", highlightthickness=0)
        self.menu.place(relx=0.20, rely=0.5, anchor="w")

        right = tk.Frame(main, bg="#101820", width=390)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label( right, text="DRIVER DASHBOARD", font=("Arial", 16, "bold"), fg="#00D9FF", bg="#101820" ).pack(pady=8)

        self.cards = {}
        for key, title, value in [
            ("status", "DRIVER STATUS", "READY"),
            ("eyes", "EYE CLOSURE", "NORMAL"),
            ("model", "EYE MODEL", "READY"),
            ("alerts", "TOTAL ALERTS", "0")
        ]:
            self.cards[key] = self.create_card(right, title, value)

        self.count_label = tk.Label( right, text="EYE: 0 | FACE: 0", font=("Arial", 9, "bold"), fg="#B0BEC5", bg="#172B3A", pady=7 )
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

        message = self.driver_status
        color = (0, 255, 0) if message == "MONITORING" else (0, 200, 255)
        cv2.putText(frame, message, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"EAR: {self.eye_value:.3f}", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)


    def toggle_car_mode(self):
        self.car_mode = not self.car_mode
        self.car_button.config( text="CAR MODE ON" if self.car_mode else "CAR MODE OFF", bg="#00A86B" if self.car_mode else "#455A64" )


    def refresh_dashboard(self):
        self.cards["status"].config(text=self.driver_status)
        self.cards["eyes"].config(text=self.eye_status)
        self.cards["model"].config(text=self.model_name)
        self.cards["alerts"].config(text=str(self.eye_count + self.face_count))
        self.count_label.config(text=f"EYE: {self.eye_count} | FACE: {self.face_count}")
