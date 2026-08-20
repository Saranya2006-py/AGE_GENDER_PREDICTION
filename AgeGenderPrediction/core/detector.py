"""
Core Age & Gender Detection Engine
===================================

This module wraps three pre-trained deep learning models (Caffe format,
loaded through OpenCV's DNN module) into a single, easy-to-use class:

    1. Face Detector   -> ResNet-10 / SSD           (locates faces in a frame)
    2. Age Predictor    -> Levi & Hassner CNN         (predicts an age bracket)
    3. Gender Predictor -> Levi & Hassner CNN         (predicts Male / Female)

Author : Mini Project - Age & Gender Prediction
"""

import os
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Paths & Constants
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

FACE_PROTO = os.path.join(MODEL_DIR, "opencv_face_detector.prototxt")
FACE_MODEL = os.path.join(MODEL_DIR, "opencv_face_detector.caffemodel")
AGE_PROTO = os.path.join(MODEL_DIR, "age_deploy.prototxt")
AGE_MODEL = os.path.join(MODEL_DIR, "age_net.caffemodel")
GENDER_PROTO = os.path.join(MODEL_DIR, "gender_deploy.prototxt")
GENDER_MODEL = os.path.join(MODEL_DIR, "gender_net.caffemodel")

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
AGE_BUCKETS = ["(0-2)", "(4-6)", "(8-12)", "(15-20)",
               "(25-32)", "(38-43)", "(48-53)", "(60-100)"]
GENDER_LIST = ["Male", "Female"]


@dataclass
class FaceResult:
    """Holds the prediction results for a single detected face."""
    box: Tuple[int, int, int, int]        # (x1, y1, x2, y2)
    gender: str
    gender_confidence: float
    age: str
    age_confidence: float


class AgeGenderDetector:
    """
    High level detector that finds every face in an image/frame and
    predicts the age bracket and gender for each one.
    """

    def __init__(self, confidence_threshold: float = 0.65, padding: int = 20):
        self._verify_models()
        self.confidence_threshold = confidence_threshold
        self.padding = padding

        self.face_net = cv2.dnn.readNet(FACE_MODEL, FACE_PROTO)
        self.age_net = cv2.dnn.readNet(AGE_MODEL, AGE_PROTO)
        self.gender_net = cv2.dnn.readNet(GENDER_MODEL, GENDER_PROTO)

    @staticmethod
    def _verify_models() -> None:
        required = [FACE_PROTO, FACE_MODEL, AGE_PROTO, AGE_MODEL, GENDER_PROTO, GENDER_MODEL]
        missing = [p for p in required if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError(
                "The following required model file(s) are missing:\n"
                + "\n".join(f"  - {m}" for m in missing)
                + "\n\nMake sure the 'models' folder was extracted alongside the code."
            )

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Return bounding boxes (x1, y1, x2, y2) for every face found."""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                      [104, 117, 123], swapRB=False, crop=False)
        self.face_net.setInput(blob)
        detections = self.face_net.forward()

        boxes = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > self.confidence_threshold:
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
        return boxes

    def predict(self, frame: np.ndarray) -> List[FaceResult]:
        """Detect every face in `frame` and predict age + gender for each."""
        h, w = frame.shape[:2]
        results: List[FaceResult] = []

        for (x1, y1, x2, y2) in self.detect_faces(frame):
            fy1 = max(0, y1 - self.padding)
            fy2 = min(h - 1, y2 + self.padding)
            fx1 = max(0, x1 - self.padding)
            fx2 = min(w - 1, x2 + self.padding)

            face = frame[fy1:fy2, fx1:fx2]
            if face.size == 0:
                continue

            blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227),
                                          MODEL_MEAN_VALUES, swapRB=False)

            self.gender_net.setInput(blob)
            gender_preds = self.gender_net.forward()
            gender_idx = int(gender_preds[0].argmax())

            self.age_net.setInput(blob)
            age_preds = self.age_net.forward()
            age_idx = int(age_preds[0].argmax())

            results.append(FaceResult(
                box=(x1, y1, x2, y2),
                gender=GENDER_LIST[gender_idx],
                gender_confidence=float(gender_preds[0][gender_idx]),
                age=AGE_BUCKETS[age_idx],
                age_confidence=float(age_preds[0][age_idx]),
            ))

        return results
