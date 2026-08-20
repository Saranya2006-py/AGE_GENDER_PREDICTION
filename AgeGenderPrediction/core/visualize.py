"""
Visualization & Reporting Helpers
==================================
Draws elegant annotations on frames and keeps a persistent CSV history
of every detection the user runs (used by both the GUI and the web app).
"""

import csv
import os
from datetime import datetime
from typing import List

import cv2

from core.detector import FaceResult

# Elegant, consistent color palette
BOX_COLOR = (46, 204, 113)     # emerald green
LABEL_BG = (33, 33, 33)        # near-black
LABEL_TEXT = (255, 255, 255)   # white
FONT = cv2.FONT_HERSHEY_SIMPLEX

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_CSV = os.path.join(BASE_DIR, "history", "detection_history.csv")


def draw_results(frame, results: List[FaceResult]):
    """Return a copy of `frame` annotated with bounding boxes + labels."""
    annotated = frame.copy()

    for r in results:
        x1, y1, x2, y2 = r.box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), BOX_COLOR, 2, cv2.LINE_AA)

        label = f"{r.gender} | Age {r.age}"
        (tw, th), baseline = cv2.getTextSize(label, FONT, 0.55, 2)

        label_y1 = max(0, y1 - th - baseline - 10)
        cv2.rectangle(annotated, (x1, label_y1), (x1 + tw + 12, y1), LABEL_BG, -1)
        cv2.putText(annotated, label, (x1 + 6, y1 - 8), FONT, 0.55, LABEL_TEXT, 2, cv2.LINE_AA)

    return annotated


def log_history(source_name: str, results: List[FaceResult]) -> None:
    """Append every detection result to a running CSV history file."""
    os.makedirs(os.path.dirname(HISTORY_CSV), exist_ok=True)
    file_exists = os.path.isfile(HISTORY_CSV)

    with open(HISTORY_CSV, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "source", "face_index", "gender",
                              "gender_confidence", "age", "age_confidence"])
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for idx, r in enumerate(results, start=1):
            writer.writerow([timestamp, source_name, idx, r.gender,
                              f"{r.gender_confidence:.3f}", r.age, f"{r.age_confidence:.3f}"])
