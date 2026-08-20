"""
Age & Gender Prediction - Command Line Interface
==================================================
Run detection on a single image or a live webcam feed directly from
the terminal.

Usage:
    python run_cli.py --image sample_images/your_photo.jpg
    python run_cli.py --webcam
"""

import argparse
import os
import sys

import cv2

from core.detector import AgeGenderDetector
from core.visualize import draw_results, log_history

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def run_on_image(detector: AgeGenderDetector, image_path: str) -> None:
    if not os.path.isfile(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        sys.exit(1)

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Could not read image: {image_path}")
        sys.exit(1)

    results = detector.predict(frame)

    if not results:
        print("No faces detected.")
    else:
        print(f"Detected {len(results)} face(s):")
        for i, r in enumerate(results, start=1):
            print(f"  Face {i}: Gender = {r.gender} "
                  f"({r.gender_confidence*100:.1f}%), "
                  f"Age = {r.age} ({r.age_confidence*100:.1f}%)")

    annotated = draw_results(frame, results)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "result_" + os.path.basename(image_path))
    cv2.imwrite(out_path, annotated)
    log_history(os.path.basename(image_path), results)
    print(f"\nAnnotated image saved to: {out_path}")

    cv2.imshow("Age & Gender Prediction - Press any key to close", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_on_webcam(detector: AgeGenderDetector) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not access the webcam.")
        sys.exit(1)

    print("Webcam started. Press 'q' to quit, 's' to save the current frame.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = detector.predict(frame)
        annotated = draw_results(frame, results)
        cv2.imshow("Age & Gender Prediction - Live Webcam", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            out_path = os.path.join(OUTPUT_DIR, "webcam_capture.jpg")
            cv2.imwrite(out_path, annotated)
            log_history("webcam", results)
            print(f"Saved frame to: {out_path}")

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Age & Gender Prediction (CLI)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to an input image")
    group.add_argument("--webcam", action="store_true", help="Use the live webcam feed")
    parser.add_argument("--confidence", type=float, default=0.65,
                         help="Minimum face detection confidence (default: 0.65)")
    args = parser.parse_args()

    detector = AgeGenderDetector(confidence_threshold=args.confidence)

    if args.image:
        run_on_image(detector, args.image)
    else:
        run_on_webcam(detector)


if __name__ == "__main__":
    main()
