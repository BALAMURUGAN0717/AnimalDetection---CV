# Animal Detection & Real-time Alert System

A computer vision web application and desktop detection system powered by OpenCV and TensorFlow MobileNet-SSD. It identifies animals in real time from live webcam feeds, uploaded images, or video files, rendering bounding boxes with confidence scores and triggering sound alerts.

---

## Features
- **Deep Learning Model**: MobileNet-SSD v3 Large trained on the COCO dataset.
- **Protected Species / Target Animals**: Elephant, Horse, Bear, Giraffe, Zebra, Dog, Cat, Cow, Sheep, Bird.
- **Web Application Interface**: Responsive web UI with live browser webcam streaming, drag-and-drop image uploads, and quick sample testing.
- **Audio Alarm**: Plays `alarm.wav` in the browser or on the desktop upon animal detection.
- **Multi-Platform Deployment**: Ready for Vercel (Serverless), Render, Railway, or local desktop execution.

---

## Project Structure

```
AnimalDetection---CV/
├── api/
│   └── index.py                           # Serverless entrypoint for Vercel
├── templates/
│   └── index.html                         # Responsive web UI dashboard
├── alarm.wav                              # Native alert audio file
├── app.py                                 # Flask web application & REST API
├── coco.names                             # 91 COCO dataset class labels
├── detect.py                              # Desktop OpenCV detection script
├── frozen_inference_graph.pb              # MobileNet-SSD pretrained weights
├── Identification_code.py                 # Object identification script
├── Procfile                               # Production web worker for Render/Railway
├── requirements.txt                       # Production dependencies (opencv-python-headless, Flask, etc.)
├── run.bat                                # Windows launcher
├── run.py                                 # Multi-mode CLI runner
├── sample_dog.jpg                         # Sample verification image
├── sample_horses.jpg                      # Sample verification image
├── ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt # TensorFlow graph configuration
└── vercel.json                            # Vercel deployment configuration
```

---

## Local Usage

### 1. Web Application (Recommended)
Double-click `run.bat` (Option 1) or run:
```bash
python run.py --web
```
Open **`http://localhost:5000`** in your browser.

### 2. Desktop Webcam / Window Mode
Run directly with local hardware webcam:
```bash
python run.py
```
*(Press `q` or `ESC` in the video window to quit)*

### 3. Test on Sample Images
```bash
python run.py --test
```

---

## Deployment Guide

### Option A: Deploy on Vercel
1. Ensure `vercel.json`, `api/index.py`, `app.py`, and `requirements.txt` are committed to your GitHub repository.
2. In your Vercel Dashboard, import the repository `AnimalDetection---CV`.
3. Vercel automatically detects the Python runtime using `vercel.json` and routes all requests to `api/index.py`.

### Option B: Deploy on Render / Railway
1. Create a new Web Service and link your GitHub repository.
2. Set the Build Command:
   ```bash
   pip install -r requirements.txt
   ```
3. Set the Start Command:
   ```bash
   gunicorn app:app
   ```
   *(Or use the included `Procfile`)*.

---

## Git Commands to Push Changes

Run these commands inside your repository folder:

```bash
git add .
git commit -m "Configure web interface, serverless routing, and deployment files"
git push origin main
```
