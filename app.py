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

# Classification taxonomy
TAXONOMY_META = {
    'elephant': {'category': 'Apex Megaherbivore', 'risk': 'CRITICAL', 'priority': 1, 'color': '#ef4444'},
    'bear': {'category': 'Apex Predator', 'risk': 'CRITICAL', 'priority': 1, 'color': '#ef4444'},
    'horse': {'category': 'Equine Herbivore', 'risk': 'ELEVATED', 'priority': 2, 'color': '#f59e0b'},
    'cow': {'category': 'Bovine Livestock', 'risk': 'ELEVATED', 'priority': 2, 'color': '#f59e0b'},
    'zebra': {'category': 'Wild Equine', 'risk': 'ELEVATED', 'priority': 2, 'color': '#f59e0b'},
    'giraffe': {'category': 'Large Herbivore', 'risk': 'ELEVATED', 'priority': 2, 'color': '#f59e0b'},
    'sheep': {'category': 'Small Livestock', 'risk': 'MONITORED', 'priority': 3, 'color': '#00e5ff'},
    'dog': {'category': 'Canine Domestic', 'risk': 'MONITORED', 'priority': 3, 'color': '#00e5ff'},
    'cat': {'category': 'Feline Domestic', 'risk': 'MONITORED', 'priority': 3, 'color': '#00e5ff'},
    'bird': {'category': 'Avian Wildlife', 'risk': 'MONITORED', 'priority': 3, 'color': '#00e5ff'}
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
    Standardized voice announcement.
    Always strictly announces 'Alert! Animal detected!' when animals are verified.
    Does not announce individual animal names.
    """
    if not animals_list:
        return "", []
    phrase = "Alert! Animal detected!"
    return phrase, [phrase]


def process_detection(img, conf_threshold=0.45, nms_threshold=0.2, target_objects=None):
    """Run MobileNet-SSD detection and return cinematic AI HUD telemetry."""
    if target_objects is None:
        target_objects = DEFAULT_ANIMALS

    start_time = time.time()
    model = get_model()
    classIds, confs, bbox = model.detect(img, confThreshold=conf_threshold, nmsThreshold=nms_threshold)
    latency_ms = round((time.time() - start_time) * 1000, 1)

    h, w = img.shape[:2]
    animals_found = []
    annotated = img.copy()

    # Cinematic Neon Cyan in BGR format: (255, 229, 0) -> RGB #00e5ff (Matches the reference poster!)
    BOX_COLOR = (255, 229, 0)
    TAG_BG_COLOR = (12, 10, 4)

    if len(classIds) != 0:
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            if classId - 1 >= len(classNames):
                continue
            className = classNames[classId - 1].strip().lower()
            if className not in target_objects:
                continue

            conf_val = float(confidence)
            if conf_val < conf_threshold:
                continue

            bx, by, bw, bh = box
            # Filter out degenerate or tiny noise bounding boxes (less than 20x20 pixels)
            if bw < 20 or bh < 20:
                continue

            meta = TAXONOMY_META.get(className, {'category': 'Wildlife', 'risk': 'MONITORED', 'priority': 3, 'color': '#00e5ff'})
            animals_found.append({
                "class": className,
                "confidence": round(conf_val * 100, 1),
                "box": [int(b) for b in box],
                "category": meta['category'],
                "risk": meta['risk'],
                "priority": meta['priority'],
                "risk_color": meta['color']
            })

            # Neon Cyan Bounding Box (2px)
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color=BOX_COLOR, thickness=2)

            # Poster-style HUD Corner Brackets
            c_len = min(20, bw // 4, bh // 4)
            cv2.line(annotated, (bx, by), (bx + c_len, by), (255, 255, 255), 2)
            cv2.line(annotated, (bx, by), (bx, by + c_len), (255, 255, 255), 2)
            cv2.line(annotated, (bx + bw, by + bh), (bx + bw - c_len, by + bh), (255, 255, 255), 2)
            cv2.line(annotated, (bx + bw, by + bh), (bx + bw, by + bh - c_len), (255, 255, 255), 2)

            # Poster-style Label Pill: e.g. "Elephant 98.7%"
            label = f"{className.capitalize()} {round(conf_val * 100, 1)}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            y1 = max(by - 6, 20)
            cv2.rectangle(annotated, (bx, y1 - th - 6), (bx + tw + 10, y1 + 4), TAG_BG_COLOR, -1)
            cv2.rectangle(annotated, (bx, y1 - th - 6), (bx + tw + 10, y1 + 4), BOX_COLOR, 1)
            cv2.putText(annotated, label, (bx + 5, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Sort detected animals by confidence descending
    animals_found.sort(key=lambda a: a['confidence'], reverse=True)

    # Encode annotated image as JPEG base64
    _, buffer = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    img_b64 = base64.b64encode(buffer).decode('utf-8')

    # Standardized voice alert (always strictly "Alert! Animal detected!")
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
            "voice_alert_announcement": "Alert! Animal detected!",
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
            "dog": os.path.join(BASE_DIR, "sample_dog.jpg"),
            "animals": os.path.join(BASE_DIR, "sample_animals.jpg")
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
    print(f"Starting Cinematic Animal Detection Web Server on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
