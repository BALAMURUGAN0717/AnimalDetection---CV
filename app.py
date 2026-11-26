import os
import sys
import base64
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file

# Resolve directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"), static_folder=os.path.join(BASE_DIR, "static"))

# Path to model files
classFile = os.path.join(BASE_DIR, "coco.names")
configPath = os.path.join(BASE_DIR, "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt")
weightsPath = os.path.join(BASE_DIR, "frozen_inference_graph.pb")
alarmPath = os.path.join(BASE_DIR, "alarm.wav")

# Default animals in COCO dataset
DEFAULT_ANIMALS = [
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe'
]

# Load class names
classNames = []
if os.path.exists(classFile):
    with open(classFile, "rt") as f:
        classNames = [line.strip() for line in f.read().splitlines() if line.strip()]

# Load detection model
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
    """Run MobileNet-SSD detection on image matrix."""
    if target_objects is None:
        target_objects = DEFAULT_ANIMALS

    model = get_model()
    classIds, confs, bbox = model.detect(img, confThreshold=conf_threshold, nmsThreshold=nms_threshold)
    
    animals_found = []
    annotated = img.copy()

    if len(classIds) != 0:
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            if classId - 1 >= len(classNames):
                continue
            className = classNames[classId - 1]
            if className in target_objects:
                animals_found.append({
                    "class": className,
                    "confidence": round(float(confidence) * 100, 1),
                    "box": [int(b) for b in box]
                })

                # Draw bounding box
                cv2.rectangle(annotated, box, color=(0, 230, 64), thickness=2)
                label = f"{className.upper()} {round(confidence * 100, 1)}%"
                
                # Label background
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                y1 = max(box[1] - 8, 20)
                cv2.rectangle(annotated, (box[0], y1 - th - 4), (box[0] + tw + 4, y1 + 4), (0, 230, 64), -1)
                cv2.putText(annotated, label, (box[0] + 2, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    if len(animals_found) > 0:
        # Alert banner on top of image
        cv2.putText(
            annotated, "WARNING: ANIMAL DETECTED!",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2
        )

    # Encode annotated image as JPEG base64
    _, buffer = cv2.imencode('.jpg', annotated)
    img_b64 = base64.b64encode(buffer).decode('utf-8')

    return animals_found, f"data:image/jpeg;base64,{img_b64}"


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
        return jsonify({"status": "healthy", "model_loaded": True, "classes_count": len(classNames)})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/detect", methods=["POST"])
def detect_api():
    try:
        conf = float(request.form.get("conf", 0.45))
        nms = float(request.form.get("nms", 0.2))
        
        img = None
        # Option 1: File upload (multipart/form-data)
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

        animals_found, annotated_b64 = process_detection(img, conf_threshold=conf, nms_threshold=nms)

        return jsonify({
            "success": True,
            "detected": len(animals_found) > 0,
            "count": len(animals_found),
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

        animals_found, annotated_b64 = process_detection(img)

        return jsonify({
            "success": True,
            "sample": name,
            "detected": len(animals_found) > 0,
            "count": len(animals_found),
            "animals": animals_found,
            "annotated_image": annotated_b64
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Animal Detection Web Server on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
