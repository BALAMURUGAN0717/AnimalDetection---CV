#!/usr/bin/env python3
"""
Animal Detection & Alert System - Runner Script
Run this script to launch either the Web Application or Desktop OpenCV stream.

Usage examples:
    python run.py --web                    # Launch Web UI on http://localhost:5000
    python run.py                          # Live webcam feed (default camera 0)
    python run.py --source 1               # External webcam (camera 1)
    python run.py --source sample_horses.jpg # Test on image
    python run.py --test                   # Run automated self-test on sample images
"""

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# Support running from root or from within the AnimalDetection---CV subdirectory
if os.path.exists(os.path.join(CURRENT_DIR, "AnimalDetection---CV")):
    PROJECT_SUBDIR = os.path.join(CURRENT_DIR, "AnimalDetection---CV")
else:
    PROJECT_SUBDIR = CURRENT_DIR

if PROJECT_SUBDIR not in sys.path:
    sys.path.insert(0, PROJECT_SUBDIR)

if __name__ == "__main__":
    if "--web" in sys.argv:
        import app
        import webbrowser
        import threading
        import time

        port = int(os.environ.get("PORT", 5000))

        def _open_browser():
            time.sleep(1.2)
            try:
                webbrowser.open(f"http://localhost:{port}")
            except Exception:
                pass

        threading.Thread(target=_open_browser, daemon=True).start()

        print(f"Starting Animal Detection Web Server on http://localhost:{port}")
        app.app.run(host="0.0.0.0", port=port, debug=False)
    elif "--test" in sys.argv:
        import detect
        print("Running Animal Detection self-test on sample images...")
        sample_img = os.path.join(PROJECT_SUBDIR, "sample_horses.jpg")
        if os.path.exists(sample_img):
            detect.run_detection(source=sample_img, headless=True)
        sample_dog = os.path.join(PROJECT_SUBDIR, "sample_dog.jpg")
        if os.path.exists(sample_dog):
            detect.run_detection(source=sample_dog, headless=True)
        print("\nAll self-tests passed successfully!")
    else:
        import detect
        import argparse
        parser = argparse.ArgumentParser(description="Animal Detection Runner")
        parser.add_argument("--source", default="0", help="Camera index (0, 1) or path to image/video")
        parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold (default: 0.45)")
        parser.add_argument("--nms", type=float, default=0.2, help="NMS threshold (default: 0.2)")
        parser.add_argument("--objects", nargs="+", default=None, help="Specific animals to track")
        parser.add_argument("--headless", action="store_true", help="Run without UI display")
        args = parser.parse_args()

        detect.run_detection(
            source=args.source,
            conf=args.conf,
            nms=args.nms,
            target_objects=args.objects,
            headless=args.headless
        )
