import cv2
import time
import os
import sys
import argparse
import threading
import wave
import math
import struct

# Force unbuffered stdout for immediate output
sys.stdout.reconfigure(line_buffering=True)

# Resolve base directory relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(BASE_DIR)

# File paths
classFile = os.path.join(BASE_DIR, "coco.names")
configPath = os.path.join(BASE_DIR, "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt")
weightsPath = os.path.join(BASE_DIR, "frozen_inference_graph.pb")
alarmPath = os.path.join(BASE_DIR, "alarm.wav")
outputImagePath = os.path.join(WORKSPACE_ROOT, "detection_output.jpg")

# Default animals in COCO dataset to monitor
DEFAULT_ANIMALS = [
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe'
]


def ensure_alarm_file():
    """Generates a default alarm wave file if it does not already exist."""
    if not os.path.exists(alarmPath):
        try:
            sample_rate = 44100
            duration = 0.5
            num_samples = int(sample_rate * duration)
            with wave.open(alarmPath, 'w') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                for i in range(num_samples):
                    f = 880 if (i // (sample_rate // 4)) % 2 == 0 else 660
                    val = int(32767.0 * 0.4 * math.sin(2.0 * math.pi * f * i / sample_rate))
                    wav.writeframesraw(struct.pack('<h', val))
        except Exception as e:
            print(f"[Warning] Could not generate alarm sound file: {e}", flush=True)


ensure_alarm_file()

# Cooldown tracking for alarm to prevent audio stutter and freezing
last_alarm_time = 0.0
ALARM_COOLDOWN = 2.0  # seconds between alarm triggers


def play_alarm():
    """Plays alarm audio asynchronously without blocking video processing."""
    global last_alarm_time
    now = time.time()
    if now - last_alarm_time < ALARM_COOLDOWN:
        return
    last_alarm_time = now

    def _play():
        try:
            import winsound
            if os.path.exists(alarmPath):
                winsound.PlaySound(alarmPath, winsound.SND_FILENAME | winsound.SND_ASYNC)
            else:
                winsound.Beep(1000, 400)
        except Exception:
            print("\a", end="", flush=True)

    threading.Thread(target=_play, daemon=True).start()


# Load class names
if not os.path.exists(classFile):
    raise FileNotFoundError(f"Missing class file: {classFile}")

with open(classFile, "rt") as f:
    classNames = [line.strip() for line in f.read().splitlines() if line.strip()]

# Load detection model
if not os.path.exists(weightsPath) or not os.path.exists(configPath):
    raise FileNotFoundError(f"Missing model files in: {BASE_DIR}")

net = cv2.dnn_DetectionModel(weightsPath, configPath)
net.setInputSize(320, 320)
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)


def getObjects(img, thres=0.45, nms=0.2, draw=True, objects=None):
    """
    Detects objects in the provided image frame.
    Returns: (processed_img, objectInfo)
    """
    if objects is None:
        objects = DEFAULT_ANIMALS

    classIds, confs, bbox = net.detect(img, confThreshold=thres, nmsThreshold=nms)
    objectInfo = []
    animal_detected = False

    if len(classIds) != 0:
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            if classId - 1 >= len(classNames):
                continue
            className = classNames[classId - 1]
            if className in objects:
                objectInfo.append([box, className, float(confidence)])
                animal_detected = True

                if draw:
                    cv2.rectangle(img, box, color=(0, 255, 0), thickness=2)
                    label = f"{className.upper()} {round(confidence * 100, 1)}%"
                    cv2.putText(
                        img, label,
                        (box[0] + 5, max(box[1] - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                    )

                print(f"[ALERT] Animal Detected: {className.upper()} ({confidence * 100:.1f}%)", flush=True)

        if animal_detected:
            play_alarm()
            if draw:
                cv2.putText(
                    img, "WARNING: ANIMAL DETECTED!",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3
                )

    return img, objectInfo


def run_detection(source="0", conf=0.45, nms=0.2, target_objects=None, headless=False):
    """Runs animal detection on webcam, image file, or video file."""
    if target_objects is None:
        target_objects = DEFAULT_ANIMALS

    print("=" * 60, flush=True)
    print("Animal Detection & Alert System", flush=True)
    print(f"Monitoring animals: {', '.join(target_objects)}", flush=True)
    print(f"Confidence threshold: {conf:.2f}", flush=True)
    print("=" * 60, flush=True)

    # Check if source is an image
    if isinstance(source, str) and not source.isdigit() and os.path.isfile(source):
        ext = os.path.splitext(source)[1].lower()
        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
            print(f"Processing static image: {source}", flush=True)
            img = cv2.imread(source)
            if img is None:
                print(f"[Error] Failed to load image: {source}", flush=True)
                return

            result, objectInfo = getObjects(img, conf, nms, objects=target_objects)
            print(f"\nDetection complete: {len(objectInfo)} animal(s) identified.", flush=True)
            for box, cname, score in objectInfo:
                print(f" - {cname}: {score * 100:.1f}% confidence", flush=True)

            # Save the annotated output image
            cv2.imwrite(outputImagePath, result)
            print(f"\n[Saved] Annotated detection output saved to: {outputImagePath}", flush=True)

            if not headless:
                try:
                    window_name = "Animal Detection Result (Press 'q' or close to exit)"
                    cv2.imshow(window_name, result)
                    while True:
                        key = cv2.waitKey(100) & 0xFF
                        if key in [ord('q'), ord('Q'), 27]:
                            break
                        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    cv2.destroyAllWindows()
                except Exception as e:
                    print(f"[Info] Window display skipped: {e}", flush=True)
            return

    # Video or Camera capture
    cam_index = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(cam_index)

    if not cap.isOpened():
        if cam_index == 0:
            print("[Info] Camera index 0 not available. Trying camera index 1...", flush=True)
            cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print(f"\n[Warning] Could not open video source: '{source}'.", flush=True)
        sample_path = os.path.join(BASE_DIR, "sample_horses.jpg")
        if os.path.exists(sample_path):
            print(f"[Info] Running demonstration on sample image: {sample_path}\n", flush=True)
            run_detection(source=sample_path, conf=conf, nms=nms, target_objects=target_objects, headless=headless)
        else:
            print("[Tip] Ensure your webcam is connected, or run with --source <image_or_video_path>", flush=True)
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nLive detection started!", flush=True)
    print("Press 'q' or 'ESC' in the window to stop.\n", flush=True)

    window_name = "Animal Detection & Alert System"
    if not headless:
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        except Exception:
            pass

    prev_time = time.time()
    try:
        while True:
            success, img = cap.read()
            if not success or img is None:
                print("[Info] End of video stream or failed to grab frame.", flush=True)
                break

            result, objectInfo = getObjects(img, conf, nms, objects=target_objects)

            # Display FPS
            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-5)
            prev_time = curr_time
            cv2.putText(
                result, f"FPS: {fps:.1f}", (result.shape[1] - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2
            )

            # Save the latest annotated frame whenever an animal is detected
            if len(objectInfo) > 0:
                cv2.imwrite(outputImagePath, result)

            if not headless:
                cv2.imshow(window_name, result)
                key = cv2.waitKey(1) & 0xFF
                if key in [ord('q'), ord('Q'), 27]:
                    print("[Info] User requested exit.", flush=True)
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            else:
                time.sleep(0.03)

    except KeyboardInterrupt:
        print("\n[Info] Interrupted by user.", flush=True)
    finally:
        cap.release()
        if not headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        print("[Info] Stream stopped and resources released cleanly.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Animal Detection with Real-time Alert")
    parser.add_argument(
        "--source", default="0",
        help="Video source: camera index (default: 0), video file path, or image file path"
    )
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold (default: 0.45)")
    parser.add_argument("--nms", type=float, default=0.2, help="NMS threshold (default: 0.2)")
    parser.add_argument(
        "--objects", nargs="+", default=None,
        help="List of animal class names to detect (e.g. --objects horse elephant zebra)"
    )
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI windows")
    args = parser.parse_args()

    run_detection(
        source=args.source,
        conf=args.conf,
        nms=args.nms,
        target_objects=args.objects,
        headless=args.headless
    )
