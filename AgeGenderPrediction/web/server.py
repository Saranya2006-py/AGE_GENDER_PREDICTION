"""
Age & Gender Prediction - Web Application (Flask backend)
============================================================
A lightweight browser-based front end for the same detection engine
used by the desktop GUI and CLI. Upload an image in the browser and
get back an annotated result plus a JSON breakdown of every face found.
"""

import base64
import os
import sys

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.detector import AgeGenderDetector
from core.visualize import draw_results, log_history

app = Flask(__name__)
detector = AgeGenderDetector()


def decode_image(file_storage) -> np.ndarray:
    data = np.frombuffer(file_storage.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def encode_image_to_base64(frame_bgr: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", frame_bgr)
    if not ok:
        raise RuntimeError("Failed to encode image")
    return base64.b64encode(buffer).decode("utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file_storage = request.files["image"]
    frame = decode_image(file_storage)
    if frame is None:
        return jsonify({"error": "Could not read the uploaded image"}), 400

    results = detector.predict(frame)
    annotated = draw_results(frame, results)
    log_history(file_storage.filename or "web_upload", results)

    payload = {
        "faces": [
            {
                "gender": r.gender,
                "gender_confidence": round(r.gender_confidence * 100, 1),
                "age": r.age,
                "age_confidence": round(r.age_confidence * 100, 1),
                "box": r.box,
            }
            for r in results
        ],
        "annotated_image": "data:image/jpeg;base64," + encode_image_to_base64(annotated),
    }
    return jsonify(payload)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
