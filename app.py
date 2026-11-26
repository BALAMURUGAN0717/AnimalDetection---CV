import os
import sys
import time
import base64
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_file

# Resolve directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Model configuration paths
classFile = os.path.join(BASE_DIR, "coco.names")
configPath = os.path.join(BASE_DIR, "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt")
weightsPath = os.path.join(BASE_DIR, "frozen_inference_graph.pb")
alarmPath = os.path.join(BASE_DIR, "alarm.wav")

# Default protected animals in COCO dataset
DEFAULT_ANIMALS = [
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe'
]

# Threat classification mapping for realistic wildlife surveillance
THREAT_LEVELS = {
    'elephant': {'level': 'CRITICAL', 'color': '#ef4444', 'desc': 'Megaherbivore / Heavy Alert'},
    'bear': {'level': 'CRITICAL', 'color': '#ef4444', 'desc': 'Apex Predator / Danger'},
    'horse': {'level': 'MEDIUM', 'color': '#f59e0b', 'desc': 'Equine / Domestic/Wild'},
    'cow': {'level': 'MEDIUM', 'color': '#f59e0b', 'desc': 'Bovine / Livestock'},
    'zebra': {'level': 'MEDIUM', 'color': '#f59e0b', 'desc': 'Wild Herbivore'},
    'giraffe': {'level': 'MEDIUM', 'color': '#f59e0b', 'desc': 'Large Herbivore'},
    'sheep': {'level': 'MONITORED', 'color': '#10b981', 'desc': 'Small Livestock'},
    'dog': {'level': 'MONITORED', 'color': '#10b981', 'desc': 'Canine / Domestic'},
    'cat': {'level': 'MONITORED', 'color': '#10b981', 'desc': 'Feline / Domestic'},
    'bird': {'level': 'MONITORED', 'color': '#10b981', 'desc': 'Avian Wildlife'}
}

# Load class names
classNames = []
if os.path.exists(classFile):
    with open(classFile, "rt") as f:
        classNames = [line.strip() for line in f.read().splitlines() if line.strip()]

# Model loader with lazy caching
net = None
def get_model():
    global net
    if net is None:
        if os.path.exists(weightsPath) and os.path.exists(configPath):
            net = cv2.dnn_DetectionModel(weightsPath, configPath)
            net.setInputSize(320, 320)
            net.setInputScale(1.0 / 127.5)
            net.setInputMean((127.5, 127.5, 127.5))
            net.setInputSwapRB(True)
        else:
            raise FileNotFoundError(f"Model files not found in {BASE_DIR}")
    return net


def process_detection(img, conf_threshold=0.45, nms_threshold=0.2, target_objects=None):
    """Run MobileNet-SSD detection and return rich telemetry."""
    if target_objects is None:
        target_objects = DEFAULT_ANIMALS

    start_time = time.time()
    model = get_model()
    classIds, confs, bbox = model.detect(img, confThreshold=conf_threshold, nmsThreshold=nms_threshold)
    latency_ms = round((time.time() - start_time) * 1000, 1)

    h, w = img.shape[:2]
    animals_found = []
    annotated = img.copy()

    if len(classIds) != 0:
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            if classId - 1 >= len(classNames):
                continue
            className = classNames[classId - 1]
            if className in target_objects:
                threat_info = THREAT_LEVELS.get(className, {'level': 'MONITORED', 'color': '#10b981', 'desc': 'Wildlife'})
                animals_found.append({
                    "class": className,
                    "confidence": round(float(confidence) * 100, 1),
                    "box": [int(b) for b in box],
                    "threat": threat_info['level'],
                    "threat_color": threat_info['color'],
                    "description": threat_info['desc']
                })

                # High-tech cyber neon green bounding box
                bx, by, bw, bh = box
                cv2.rectangle(annotated, box, color=(0, 255, 140), thickness=2)

                # Corner targeting bracket accents
                c_len = min(20, bw // 4, bh // 4)
                # Top-left corner
                cv2.line(annotated, (bx, by), (bx + c_len, by), (0, 255, 255), 3)
                cv2.line(annotated, (bx, by), (bx, by + c_len), (0, 255, 255), 3)
                # Bottom-right corner
                cv2.line(annotated, (bx + bw, by + bh), (bx + bw - c_len, by + bh), (0, 255, 255), 3)
                cv2.line(annotated, (bx + bw, by + bh), (bx + bw, by + bh - c_len), (0, 255, 255), 3)

                # Label tag
                label = f"{className.upper()} {round(confidence * 100, 1)}%"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                y1 = max(by - 8, 24)
                cv2.rectangle(annotated, (bx, y1 - th - 6), (bx + tw + 8, y1 + 4), (10, 25, 15), -1)
                cv2.rectangle(annotated, (bx, y1 - th - 6), (bx + tw + 8, y1 + 4), (0, 255, 140), 1)
                cv2.putText(annotated, label, (bx + 4, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 140), 2)

    if len(animals_found) > 0:
        # Alert HUD Banner on top
        cv2.rectangle(annotated, (15, 15), (min(w - 15, 450), 55), (15, 15, 30), -1)
        cv2.rectangle(annotated, (15, 15), (min(w - 15, 450), 55), (0, 70, 255), 2)
        cv2.putText(
            annotated, "! WILDLIFE INTRUSION DETECTED !",
            (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 120, 255), 2
        )

    # Encode annotated image as JPEG base64
    _, buffer = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    img_b64 = base64.b64encode(buffer).decode('utf-8')

    return animals_found, f"data:image/jpeg;base64,{img_b64}", latency_ms, {"width": w, "height": h}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/alarm.wav")
@app.route("/static/alarm.wav")
def serve_alarm():
    if os.path.exists(alarmPath):
        return send_file(alarmPath, mimetype="audio/wav")
    return ("Audio not found", 404)


@app.route("/api/health")
def health():
    try:
        get_model()
        return jsonify({
            "status": "online",
            "model": "MobileNet-SSD v3 Large",
            "classes_count": len(classNames),
            "protected_species": DEFAULT_ANIMALS,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/detect", methods=["POST"])
def detect_api():
    try:
        conf = float(request.form.get("conf", 0.45))
        nms = float(request.form.get("nms", 0.2))

        img = None
        # Option 1: File upload
        if "image" in request.files:
            file = request.files["image"]
            if file.filename != "":
                file_bytes = np.frombuffer(file.read(), np.uint8)
                img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        # Option 2: JSON payload with Base64 image
        elif request.is_json:
            data = request.get_json()
            b64_data = data.get("image", "")
            if b64_data:
                if "," in b64_data:
                    b64_data = b64_data.split(",")[1]
                file_bytes = np.frombuffer(base64.b64decode(b64_data), np.uint8)
                img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                conf = float(data.get("conf", conf))
                nms = float(data.get("nms", nms))

        if img is None:
            return jsonify({"success": False, "error": "No valid image provided"}), 400

        animals_found, annotated_b64, latency_ms, dims = process_detection(
            img, conf_threshold=conf, nms_threshold=nms
        )

        highest_conf = max([a['confidence'] for a in animals_found], default=0.0)

        return jsonify({
            "success": True,
            "detected": len(animals_found) > 0,
            "count": len(animals_found),
            "highest_confidence": highest_conf,
            "latency_ms": latency_ms,
            "dimensions": dims,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "animals": animals_found,
            "annotated_image": annotated_b64
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/sample/<name>")
def sample_api(name):
    try:
        valid_samples = {
            "horses": os.path.join(BASE_DIR, "sample_horses.jpg"),
            "dog": os.path.join(BASE_DIR, "sample_dog.jpg")
        }

        file_path = valid_samples.get(name.lower())
        if not file_path or not os.path.exists(file_path):
            return jsonify({"success": False, "error": f"Sample '{name}' not found"}), 404

        img = cv2.imread(file_path)
        if img is None:
            return jsonify({"success": False, "error": "Could not read sample image"}), 500

        animals_found, annotated_b64, latency_ms, dims = process_detection(img)
        highest_conf = max([a['confidence'] for a in animals_found], default=0.0)

        return jsonify({
            "success": True,
            "sample": name,
            "detected": len(animals_found) > 0,
            "count": len(animals_found),
            "highest_confidence": highest_conf,
            "latency_ms": latency_ms,
            "dimensions": dims,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "animals": animals_found,
            "annotated_image": annotated_b64
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Animal Detection Web Server on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
