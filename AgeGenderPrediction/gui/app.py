"""
Age & Gender Prediction - Desktop GUI
=======================================
A clean, dark-themed Tkinter application built on top of the shared
`core` detection engine. Supports static image analysis and live
webcam detection, with an on-screen results panel and one-click saving.
"""

import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

from core.detector import AgeGenderDetector
from core.visualize import draw_results, log_history

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ---- Theme -------------------------------------------------------------
BG = "#121417"
PANEL = "#1c1f24"
ACCENT = "#2ecc71"
ACCENT_DARK = "#25a25a"
TEXT_PRIMARY = "#f5f6f7"
TEXT_SECONDARY = "#9aa0a6"
CANVAS_BG = "#0a0b0d"
FONT_TITLE = ("Segoe UI", 18, "bold")
FONT_SUB = ("Segoe UI", 10)
FONT_BODY = ("Segoe UI", 10)
FONT_MONO = ("Consolas", 10)


class AgeGenderApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Age & Gender Prediction")
        self.root.geometry("1080x680")
        self.root.minsize(920, 600)
        self.root.configure(bg=BG)

        self.detector = AgeGenderDetector()
        self.current_frame = None          # raw BGR frame currently shown
        self.current_results = []
        self.current_source_name = "image"
        self.webcam_running = False
        self.cap = None

        self._build_style()
        self._build_layout()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Accent.TButton",
                         background=ACCENT, foreground="#0a0b0d",
                         font=("Segoe UI", 10, "bold"), padding=8, borderwidth=0)
        style.map("Accent.TButton", background=[("active", ACCENT_DARK)])
        style.configure("Secondary.TButton",
                         background="#2b2f36", foreground=TEXT_PRIMARY,
                         font=("Segoe UI", 10), padding=8, borderwidth=0)
        style.map("Secondary.TButton", background=[("active", "#383e47")])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL,
                         foreground=TEXT_PRIMARY, rowheight=26, borderwidth=0)
        style.configure("Treeview.Heading", background="#252a31",
                         foreground=TEXT_PRIMARY, font=("Segoe UI", 9, "bold"))

    def _build_layout(self):
        # Header ----------------------------------------------------------------
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=24, pady=(20, 10))

        tk.Label(header, text="Age & Gender Prediction", bg=BG,
                 fg=TEXT_PRIMARY, font=FONT_TITLE).pack(anchor="w")
        tk.Label(header, text="Deep-learning powered facial analysis  •  OpenCV DNN",
                 bg=BG, fg=TEXT_SECONDARY, font=FONT_SUB).pack(anchor="w")

        # Body: left = image canvas, right = controls/results -------------------
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=10)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # Canvas panel
        canvas_panel = tk.Frame(body, bg=PANEL)
        canvas_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.canvas = tk.Label(canvas_panel, bg=CANVAS_BG,
                                text="No image loaded\n\nUpload an image or start the webcam",
                                fg=TEXT_SECONDARY, font=FONT_BODY)
        self.canvas.pack(fill="both", expand=True, padx=2, pady=2)

        # Right panel
        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(2, weight=1)

        # Controls
        controls = tk.Frame(right, bg=PANEL)
        controls.pack(fill="x", pady=(0, 12))
        pad = {"padx": 10, "pady": (10, 6)}

        tk.Label(controls, text="CONTROLS", bg=PANEL, fg=TEXT_SECONDARY,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", **pad)

        ttk.Button(controls, text="Upload Image", style="Accent.TButton",
                   command=self.upload_image).pack(fill="x", padx=10, pady=4)
        self.webcam_btn = ttk.Button(controls, text="Start Webcam", style="Secondary.TButton",
                                      command=self.toggle_webcam)
        self.webcam_btn.pack(fill="x", padx=10, pady=4)
        ttk.Button(controls, text="Save Annotated Result", style="Secondary.TButton",
                   command=self.save_result).pack(fill="x", padx=10, pady=(4, 12))

        # Status
        self.status_var = tk.StringVar(value="Ready.")
        tk.Label(right, textvariable=self.status_var, bg=BG, fg=TEXT_SECONDARY,
                 font=("Segoe UI", 9), anchor="w", wraplength=340,
                 justify="left").pack(fill="x", pady=(0, 12))

        # Results panel
        results_panel = tk.Frame(right, bg=PANEL)
        results_panel.pack(fill="both", expand=True)
        tk.Label(results_panel, text="DETECTED FACES", bg=PANEL, fg=TEXT_SECONDARY,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=10, pady=(10, 6))

        columns = ("face", "gender", "gender_conf", "age", "age_conf")
        self.tree = ttk.Treeview(results_panel, columns=columns, show="headings", height=10)
        headings = {"face": "#", "gender": "Gender", "gender_conf": "Conf.",
                    "age": "Age Range", "age_conf": "Conf."}
        widths = {"face": 30, "gender": 70, "gender_conf": 55, "age": 90, "age_conf": 55}
        for col in columns:
            self.tree.heading(col, text=headings[col])
            self.tree.column(col, width=widths[col], anchor="center")
        self.tree.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # Footer
        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=24, pady=(0, 16))
        tk.Label(footer, text="Results are logged to history/detection_history.csv",
                 bg=BG, fg=TEXT_SECONDARY, font=("Segoe UI", 8)).pack(anchor="w")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def upload_image(self):
        if self.webcam_running:
            self.toggle_webcam()

        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not path:
            return

        frame = cv2.imread(path)
        if frame is None:
            messagebox.showerror("Error", "Could not read the selected image.")
            return

        self.current_source_name = os.path.basename(path)
        self._process_and_display(frame)

    def toggle_webcam(self):
        if self.webcam_running:
            self.webcam_running = False
            self.webcam_btn.config(text="Start Webcam")
            self.status_var.set("Webcam stopped.")
            if self.cap:
                self.cap.release()
                self.cap = None
            return

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not access the webcam.")
            self.cap = None
            return

        self.webcam_running = True
        self.webcam_btn.config(text="Stop Webcam")
        self.current_source_name = "webcam"
        self.status_var.set("Webcam running... analyzing frames live.")
        threading.Thread(target=self._webcam_loop, daemon=True).start()

    def _webcam_loop(self):
        while self.webcam_running and self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                break
            self._process_and_display(frame, log=False)

    def save_result(self):
        if self.current_frame is None:
            messagebox.showinfo("Nothing to save", "Analyze an image or start the webcam first.")
            return

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        annotated = draw_results(self.current_frame, self.current_results)
        out_name = f"result_{self.current_source_name}"
        if not out_name.lower().endswith((".jpg", ".jpeg", ".png")):
            out_name += ".jpg"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        cv2.imwrite(out_path, annotated)
        log_history(self.current_source_name, self.current_results)
        self.status_var.set(f"Saved to {out_path}")
        messagebox.showinfo("Saved", f"Annotated image saved to:\n{out_path}")

    # ------------------------------------------------------------------
    # Core processing / rendering
    # ------------------------------------------------------------------
    def _process_and_display(self, frame, log: bool = True):
        results = self.detector.predict(frame)
        annotated = draw_results(frame, results)

        self.current_frame = frame
        self.current_results = results

        self._render_canvas(annotated)
        self._render_table(results)

        if not self.webcam_running:
            self.status_var.set(f"Detected {len(results)} face(s) in '{self.current_source_name}'.")
        if log and results:
            log_history(self.current_source_name, results)

    def _render_canvas(self, annotated_bgr):
        rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)

        max_w, max_h = 620, 560
        img.thumbnail((max_w, max_h), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)

        self.canvas.configure(image=photo, text="")
        self.canvas.image = photo  # keep a reference

    def _render_table(self, results):
        for row in self.tree.get_children():
            self.tree.delete(row)
        for i, r in enumerate(results, start=1):
            self.tree.insert("", "end", values=(
                i, r.gender, f"{r.gender_confidence*100:.0f}%",
                r.age, f"{r.age_confidence*100:.0f}%"
            ))

    def on_close(self):
        self.webcam_running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()


def launch():
    root = tk.Tk()
    app = AgeGenderApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    launch()
