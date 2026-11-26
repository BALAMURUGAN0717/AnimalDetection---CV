import cv2
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

thres = 0.45  # Threshold to detect object

classNames = []
classFile = os.path.join(BASE_DIR, "coco.names")
with open(classFile, "rt") as f:
    classNames = [line.strip() for line in f.read().splitlines() if line.strip()]

configPath = os.path.join(BASE_DIR, "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt")
weightsPath = os.path.join(BASE_DIR, "frozen_inference_graph.pb")

net = cv2.dnn_DetectionModel(weightsPath, configPath)
net.setInputSize(320, 320)
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

# Try camera 0 first, then camera 1
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("[Error] No camera available. Please connect a webcam or use detect.py with --source <image_path>")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Starting Object Identification. Press 'q' to quit.")

try:
    while True:
        success, img = cap.read()
        if not success or img is None:
            print("[Info] Camera stream ended.")
            break

        classIds, confs, bbox = net.detect(img, confThreshold=thres)

        if len(classIds) != 0:
            for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
                if classId - 1 < len(classNames):
                    className = classNames[classId - 1]
                    cv2.rectangle(img, box, color=(0, 255, 0), thickness=2)
                    cv2.putText(
                        img, className.upper(), (box[0] + 10, box[1] + 30),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2
                    )
                    cv2.putText(
                        img, f"{round(confidence * 100, 2)}%", (box[0] + 200, box[1] + 30),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2
                    )

        cv2.imshow("Output", img)
        key = cv2.waitKey(1) & 0xFF
        if key in [ord('q'), ord('Q'), 27]:
            break
        if cv2.getWindowProperty("Output", cv2.WND_PROP_VISIBLE) < 1:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
