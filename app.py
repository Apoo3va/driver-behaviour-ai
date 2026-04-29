"""
app.py
======
Flask backend for the Driver Behaviour Prediction UI.
Loads model.pkl and serves predictions via REST API.

Render (cloud) mode: set env var IS_CLOUD=true
Local mode:         IS_CLOUD is not set / false
"""

import pickle
import os
import json
import itertools
import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify, Response
import numpy as np

# ─── Cloud / Local mode detection ─────────────────────────────────────────────
# On Render, add IS_CLOUD=true in the Environment Variables section.
IS_CLOUD = os.environ.get("IS_CLOUD", "false").lower() == "true"

if not IS_CLOUD:
    try:
        import cv2
        from driver_monitor2 import (
            detect_face, detect_open_eyes, detect_phone_heuristic,
            draw_hud, DROWSY_FRAMES_THRESHOLD
        )
    except Exception as e:
        print(f"[WARN] Webcam/OpenCV unavailable ({e}). Switching to cloud mode.")
        IS_CLOUD = True

app = Flask(__name__)

# ─── Load model bundle once at startup ────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model_bundle = None

def load_model():
    global model_bundle
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"model.pkl not found at {MODEL_PATH}.\n"
            "Please run:  python3 train_model.py"
        )
    with open(MODEL_PATH, "rb") as f:
        model_bundle = pickle.load(f)
    print(f"✅  Model loaded — classes: {model_bundle['classes']}")
    print(f"   Metrics: {model_bundle['metrics']}")

load_model()

# ─── Class metadata ────────────────────────────────────────────────────────────
CLASS_META = {
    "Safe": {
        "icon"       : "🟢",
        "color"      : "#22c55e",
        "gradient"   : "linear-gradient(135deg, #16a34a55, #22c55e33)",
        "description": "The driver is operating the vehicle safely — attentive, controlled speed and smooth inputs.",
        "risk"       : "Low",
        "advice"     : "Great driving! Maintain this safe behaviour throughout your journey.",
    },
    "Aggressive": {
        "icon"       : "🔴",
        "color"      : "#ef4444",
        "gradient"   : "linear-gradient(135deg, #dc262655, #ef444433)",
        "description": "Aggressive driving detected — high speed, sharp steering or heavy braking observed.",
        "risk"       : "High",
        "advice"     : "Reduce speed, smooth out steering inputs and maintain safe following distances.",
    },
    "Distracted": {
        "icon"       : "🟡",
        "color"      : "#f59e0b",
        "gradient"   : "linear-gradient(135deg, #d9770655, #f59e0b33)",
        "description": "Driver appears distracted — elevated phone usage, lane deviation or slow reaction time.",
        "risk"       : "Medium",
        "advice"     : "Put the phone away, focus on the road and reduce lane deviation.",
    },
}

# ─── Feature metadata for UI (ranges, units, descriptions) ────────────────────
FEATURE_META = {
    "speed_kmph"      : {"label": "Speed",            "unit": "km/h",  "min": 0,   "max": 150, "step": 0.1,  "default": 60},
    "accel_x"         : {"label": "Longitudinal Accel","unit": "m/s²",  "min": 0,   "max": 1,   "step": 0.01, "default": 0.5},
    "accel_y"         : {"label": "Lateral Accel",     "unit": "m/s²",  "min": 0,   "max": 1,   "step": 0.01, "default": 0.3},
    "brake_pressure"  : {"label": "Brake Pressure",    "unit": "%",     "min": 0,   "max": 75,  "step": 0.1,  "default": 20},
    "steering_angle"  : {"label": "Steering Angle",    "unit": "°",     "min": -60, "max": 60,  "step": 0.1,  "default": 0},
    "throttle"        : {"label": "Throttle",           "unit": "%",     "min": 0,   "max": 100, "step": 0.1,  "default": 50},
    "lane_deviation"  : {"label": "Lane Deviation",    "unit": "m",     "min": 0,   "max": 3,   "step": 0.01, "default": 0.5},
    "phone_usage"     : {"label": "Phone Usage",        "unit": "prob",  "min": 0,   "max": 1,   "step": 0.01, "default": 0.0},
    "headway_distance": {"label": "Headway Distance",  "unit": "m",     "min": 0,   "max": 60,  "step": 0.1,  "default": 30},
    "reaction_time"   : {"label": "Reaction Time",     "unit": "s",     "min": 0.5, "max": 2.5, "step": 0.01, "default": 1.0},
}

# ─── Vision State ─────────────────────────────────────────────────────────────
global_vision_status = "NO DRIVER"

# Cloud demo: cycle states every 4 seconds to simulate the vision monitor
_DEMO_STATES  = ["SAFE", "SAFE", "DISTRACTED", "DROWSY", "USING PHONE", "SAFE"]
_demo_cycle   = itertools.cycle(_DEMO_STATES)
_demo_last_t  = 0.0
_demo_current = "SAFE"

def _get_demo_status():
    global _demo_last_t, _demo_current
    if time.time() - _demo_last_t > 4:
        _demo_current = next(_demo_cycle)
        _demo_last_t  = time.time()
    return _demo_current


def gen_frames():
    """Generator: reads webcam, runs detection, yields MJPEG frames."""
    global global_vision_status
    cap = cv2.VideoCapture(0)
    drowsy_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp_str = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        face, face_type = detect_face(gray_eq)
        status     = "NO DRIVER"
        left_open  = False
        right_open = False

        if face is not None:
            fx, fy, fw, fh = face
            face_area = fw * fh

            box_clr = (0, 220, 220) if face_type == "profile" else (180, 180, 255)
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), box_clr, 2)
            cv2.putText(frame, face_type, (fx, fy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_clr, 1, cv2.LINE_AA)

            face_roi_gray = gray_eq[fy:fy + fh, fx:fx + fw]
            face_roi_clr  = frame[fy:fy + fh, fx:fx + fw]

            if face_type == "frontal":
                left_open, right_open = detect_open_eyes(face_roi_gray, fw, fh)
                half_w  = fw // 2
                upper_h = int(fh * 0.55)
                l_clr = (0, 230, 80) if left_open  else (0, 0, 255)
                r_clr = (0, 230, 80) if right_open else (0, 0, 255)
                cv2.rectangle(face_roi_clr, (half_w, 0), (fw, upper_h), l_clr, 1)
                cv2.rectangle(face_roi_clr, (0, 0), (half_w, upper_h), r_clr, 1)

                if not left_open or not right_open:
                    drowsy_counter += 1
                else:
                    drowsy_counter = max(0, drowsy_counter - 3)

            is_drowsy = drowsy_counter >= DROWSY_FRAMES_THRESHOLD

            chin_y  = fy + fh
            below_h = min(fh, frame.shape[0] - chin_y)
            using_phone = False
            if below_h > 20:
                below_roi   = gray[chin_y:chin_y + below_h, fx:fx + fw]
                using_phone = detect_phone_heuristic(below_roi, face_area)

            if using_phone:
                status = "USING PHONE"
                cv2.putText(frame, "! PHONE DETECTED !",
                            (fx, max(fy - 12, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            elif is_drowsy:
                status = "DROWSY"
                cv2.putText(frame, "! DROWSINESS ALERT !",
                            (fx, max(fy - 12, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 60, 255), 2, cv2.LINE_AA)
            elif face_type == "profile" or not left_open or not right_open:
                status = "DISTRACTED"
            else:
                status = "SAFE"
        else:
            drowsy_counter = 0

        global_vision_status = status
        draw_hud(frame, status, timestamp_str, left_open, right_open, drowsy_counter, face_type)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template(
        "index.html",
        feature_meta=FEATURE_META,
        feature_order=list(model_bundle["feature_cols"]),
        model_metrics=model_bundle["metrics"],
        classes=model_bundle["classes"],
        is_cloud=IS_CLOUD,
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data         = request.get_json(force=True)
        feature_cols = model_bundle["feature_cols"]
        values = [float(data.get(col, 0)) for col in feature_cols]
        X = np.array(values).reshape(1, -1)

        pipeline = model_bundle["pipeline"]
        le       = model_bundle["label_encoder"]

        pred_idx   = int(pipeline.predict(X)[0])
        pred_proba = pipeline.predict_proba(X)[0].tolist()
        pred_label = le.inverse_transform([pred_idx])[0]

        classes   = model_bundle["classes"]
        proba_map = {cls: round(prob * 100, 2)
                     for cls, prob in zip(classes, pred_proba)}
        meta = CLASS_META.get(pred_label, {})

        return jsonify({
            "success"      : True,
            "prediction"   : pred_label,
            "confidence"   : round(max(pred_proba) * 100, 2),
            "probabilities": proba_map,
            "meta"         : meta,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/model-info")
def model_info():
    return jsonify({
        "classes"   : model_bundle["classes"],
        "features"  : model_bundle["feature_cols"],
        "metrics"   : model_bundle["metrics"],
        "model_type": type(model_bundle["pipeline"].named_steps["classifier"]).__name__,
    })


@app.route("/video_feed")
def video_feed():
    if IS_CLOUD:
        svg = (
            b'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360">'
            b'<rect width="640" height="360" fill="#040714"/>'
            b'<text x="320" y="150" font-family="sans-serif" font-size="28" '
            b'fill="#4f8ef7" text-anchor="middle">\xf0\x9f\x93\xb7</text>'
            b'<text x="320" y="195" font-family="sans-serif" font-size="18" '
            b'fill="#4f8ef7" text-anchor="middle">Cloud Demo Mode</text>'
            b'<text x="320" y="230" font-family="sans-serif" font-size="13" '
            b'fill="#8b9ec7" text-anchor="middle">Webcam unavailable on server.</text>'
            b'<text x="320" y="255" font-family="sans-serif" font-size="13" '
            b'fill="#8b9ec7" text-anchor="middle">Run locally for live detection.</text>'
            b'</svg>'
        )
        return Response(svg, mimetype="image/svg+xml")
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/vision_status")
def vision_status():
    if IS_CLOUD:
        return jsonify({"vision_status": _get_demo_status(), "demo": True})
    global global_vision_status
    return jsonify({"vision_status": global_vision_status, "demo": False})


# ─── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    mode = "☁️  Cloud Demo" if IS_CLOUD else "🎥 Local (webcam active)"
    print(f"\n🚗  Driver Behaviour Prediction UI  [{mode}]")
    print(f"   Open: http://127.0.0.1:{os.environ.get('PORT', 5000)}\n")
    app.run(
        debug=False,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )
