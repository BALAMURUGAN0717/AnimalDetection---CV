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

# Default monitored wildlife and domestic species in COCO dataset
DEFAULT_ANIMALS = [
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe'
]

# Threat priority hierarchy: CRITICAL (1) > ELEVATED (2) > MONITORED (3)
TAXONOMY_META = {
    'elephant': {'category': 'Apex Megaherbivore', 'risk': 'CRITICAL', 'priority': 1, 'color': '#ef4444'},
    'bear': {'category': 'Apex Predator', 'risk': 'CRITICAL', 'priority': 1, 'color': '#ef4444'},
    'horse': {'category': 'Equine Herbivore', 'risk': 'ELEVATED', 'priority': 2, 'color': '#f59e0b'},
    'cow': {'category': 'Bovine Livestock', 'risk': 'ELEVATED', 'priority': 2, 'color': '#f59e0b'},
    'zebra': {'category': 'Wild Equine', 'risk': 'ELEVATED', 'priority': 2, 'color': '#f59e0b'},
    'giraffe': {'category': 'Large Herbivore', 'risk': 'ELEVATED', 'priority': 2, 'color': '#f59e0b'},
    'sheep': {'category': 'Small Livestock', 'risk': 'MONITORED', 'priority': 3, 'color': '#3b82f6'},
    'dog': {'category': 'Canine Domestic', 'risk': 'MONITORED', 'priority': 3, 'color': '#3b82f6'},
    'cat': {'category': 'Feline Domestic', 'risk': 'MONITORED', 'priority': 3, 'color': '#3b82f6'},
    'bird': {'category': 'Avian Wildlife', 'risk': 'MONITORED', 'priority': 3, 'color': '#3b82f6'}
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


def format_voice_alerts(animals_list):
    """
    Formulates professional, natural English voice announcements
    ordered by threat priority.
    """
    if not animals_list:
        return "", []

    # Deduplicate while preserving highest confidence and threat priority
    distinct_classes = []
    seen = set()
    
    # Sort animals by threat priority first (1=Critical, 2=Elevated, 3=Monitored), then confidence
    sorted_animals = sorted(
        animals_list,
        key=lambda a: (TAXONOMY_META.get(a['class'], {}).get('priority', 3), -a['confidence'])
    )

    for a in sorted_animals:
        c = a['class'].lower()
        if c not in seen:
            seen.add(c)
            distinct_classes.append(c)

    # Generate individual speech items for sequential queueing
    speech_items = [f"Alert! {name.capitalize()} detected!" for name in distinct_classes]

    # Generate unified combined announcement
    if len(distinct_classes) == 1:
        combined = f"Alert! {distinct_classes[0].capitalize()} detected!"
    elif len(distinct_classes) == 2:
        combined = f"Alert! {distinct_classes[0].capitalize()} and {distinct_classes[1].capitalize()} detected!"
    else:
        first_two = f"{distinct_classes[0].capitalize()}, {distinct_classes[1].capitalize()}"
        combined = f"Alert! Multiple animals detected, including {first_two}, and others!"

    return combined, speech_items


def process_detection(img, conf_threshold=0.45, nms_threshold=0.2, target_objects=None):
    """Run MobileNet-SSD detection and return enterprise-grade telemetry with voice metadata."""
    if target_objects is None:
        target_objects = DEFAULT_ANIMALS

    start_time = time.time()
    model = get_model()
    classIds, confs, bbox = model.detect(img, confThreshold=conf_threshold, nmsThreshold=nms_threshold)
    latency_ms = round((time.time() - start_time) * 1000, 1)

    h, w = img.shape[:2]
    animals_found = []
    annotated = img.copy()

    # Electric Blue in BGR: (246, 130, 59) -> RGB #3b82f6
    BOX_COLOR = (246, 130, 59)
    TAG_BG_COLOR = (24, 20, 15)

    if len(classIds) != 0:
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            if classId - 1 >= len(classNames):
                continue
            className = classNames[classId - 1]
            if className in target_objects:
                meta = TAXONOMY_META.get(className, {'category': 'Wildlife', 'risk': 'MONITORED', 'priority': 3, 'color': '#3b82f6'})
                animals_found.append({
                    "class": className,
                    "confidence": round(float(confidence) * 100, 1),
                    "box": [int(b) for b in box],
                    "category": meta['category'],
                    "risk": meta['risk'],
                    "priority": meta['priority'],
                    "risk_color": meta['color']
                })

                bx, by, bw, bh = box
                
                # Refined 2px border in electric blue
                cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color=BOX_COLOR, thickness=2)

                # Modern corner accents
                c_len = min(16, bw // 4, bh // 4)
                cv2.line(annotated, (bx, by), (bx + c_len, by), (255, 200, 100), 2)
                cv2.line(annotated, (bx, by), (bx, by + c_len), (255, 200, 100), 2)
                cv2.line(annotated, (bx + bw, by + bh), (bx + bw - c_len, by + bh), (255, 200, 100), 2)
                cv2.line(annotated, (bx + bw, by + bh), (bx + bw, by + bh - c_len), (255, 200, 100), 2)

                # Crisp pill label
                label = f"{className.upper()}  {round(confidence * 100, 1)}%"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                y1 = max(by - 6, 20)
                cv2.rectangle(annotated, (bx, y1 - th - 6), (bx + tw + 10, y1 + 4), TAG_BG_COLOR, -1)
                cv2.rectangle(annotated, (bx, y1 - th - 6), (bx + tw + 10, y1 + 4), BOX_COLOR, 1)
                cv2.putText(annotated, label, (bx + 5, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    # Encode annotated image as JPEG base64
    _, buffer = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    img_b64 = base64.b64encode(buffer).decode('utf-8')

    # Generate smart voice alerts
    voice_announcement, speech_items = format_voice_alerts(animals_found)

    return animals_found, f"data:image/jpeg;base64,{img_b64}", latency_ms, {"width": w, "height": h}, voice_announcement, speech_items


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
            "status": "operational",
            "model_version": "MobileNet-SSD v3 Large COCO",
            "classes_count": len(classNames),
            "monitored_species": DEFAULT_ANIMALS,
            "voice_alert_system": "Smart Voice & Sound Alert Engine (Web Speech + Native)",
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({"status": "degraded", "message": str(e)}), 500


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
            return jsonify({"success": False, "error": "No valid image data provided"}), 400

        animals_found, annotated_b64, latency_ms, dims, voice_announcement, speech_items = process_detection(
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
            "voice_announcement": voice_announcement,
            "speech_items": speech_items,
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
            return jsonify({"success": False, "error": f"Sample dataset '{name}' not found"}), 404

        img = cv2.imread(file_path)
        if img is None:
            return jsonify({"success": False, "error": "Could not read sample file"}), 500

        animals_found, annotated_b64, latency_ms, dims, voice_announcement, speech_items = process_detection(img)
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
            "voice_announcement": voice_announcement,
            "speech_items": speech_items,
            "annotated_image": annotated_b64
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Enterprise Animal Detection Web Server on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
