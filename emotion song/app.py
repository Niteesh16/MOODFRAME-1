import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import base64
import cv2
import numpy as np
from deepface import DeepFace
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
from collections import deque
import threading

# Backend is now a pure API server. The frontend (static/index.html) calls
# these endpoints directly via fetch() instead of Flask rendering the page.
#
# Camera handling has moved entirely to the BROWSER (getUserMedia), so this
# works the same whether the page is opened on the laptop or on a phone --
# whichever device's browser opens the page uses ITS OWN camera, and sends
# captured frames here over HTTP for analysis. The old cv2.VideoCapture(0)
# background thread (which only ever read the laptop's webcam) is removed.
app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)  # allow phone browsers on the LAN to call this API

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

current_emotion = None
emotion_locked = False
detection_active = True
history = deque(maxlen=5)
lock = threading.Lock()

song_links = {
    "happy": "/static/music/happy.m4a",
    "sad": "/static/music/sad.m4a",
    "angry": "/static/music/angry.m4a",
    "fear": "/static/music/fear.m4a",
    "surprise": "/static/music/surprise.m4a",
    "disgust": "/static/music/disgust.m4a",
    "neutral": "/static/music/neutral.m4a",
    "contempt": "/static/music/contempt.m4a",
}


def decode_frame(data_url_or_b64):
    """Decode a base64 / data-URL JPEG string (sent by the browser) into a cv2 BGR frame."""
    if "," in data_url_or_b64:
        # strip "data:image/jpeg;base64," prefix if present
        data_url_or_b64 = data_url_or_b64.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url_or_b64)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return frame


@app.route("/")
def index():
    # Serves the static frontend file. The frontend itself now calls /init
    # to reset state, instead of the backend doing it on page render.
    return send_from_directory(app.static_folder, "index.html")


@app.route("/init")
def init():
    """Called by the frontend on load/start to reset detection state."""
    global current_emotion, emotion_locked, detection_active
    with lock:
        current_emotion = None
        emotion_locked = False
        detection_active = True
        history.clear()
    return jsonify({"status": "initialized"})


@app.route("/analyze_frame", methods=["POST"])
def analyze_frame():
    """
    Receives a single JPEG frame captured by the browser (laptop OR phone
    camera, whichever device is viewing the page), runs face detection +
    DeepFace emotion analysis on it, and returns the result so the frontend
    can draw a box/label on its own <canvas> overlay.

    Expected JSON body: { "image": "data:image/jpeg;base64,..." }
    """
    global current_emotion, emotion_locked

    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")
    if not image_data:
        return jsonify({"error": "no image provided"}), 400

    try:
        frame = decode_frame(image_data)
    except Exception as e:
        return jsonify({"error": f"could not decode image: {e}"}), 400

    if frame is None:
        return jsonify({"error": "could not decode image"}), 400

    with lock:
        active = detection_active
        locked = emotion_locked
        emotion = current_emotion

    if not active:
        return jsonify({"detection_active": False, "locked": locked,
                         "emotion": emotion, "faces": []})

    if locked:
        # Already locked onto an emotion -- no need to keep running DeepFace.
        return jsonify({"detection_active": True, "locked": True,
                         "emotion": emotion, "faces": []})

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    face_results = []
    h_frame, w_frame = frame.shape[:2]

    for (x, y, w, h) in faces:
        face_crop = frame[y:y + h, x:x + w]
        detected = None
        try:
            result = DeepFace.analyze(face_crop, actions=["emotion"], enforce_detection=False, silent=True)
            detected = result[0]["dominant_emotion"]

            with lock:
                history.append(detected)
                if len(history) == history.maxlen and len(set(history)) == 1:
                    current_emotion = detected
                    emotion_locked = True
        except Exception as e:
            print("DeepFace error:", e)

        # Return box as fractions of frame size so the frontend can scale it
        # to whatever size the <video>/<canvas> is actually displayed at.
        face_results.append({
            "x": x / w_frame,
            "y": y / h_frame,
            "w": w / w_frame,
            "h": h / h_frame,
            "emotion": detected,
        })

    with lock:
        locked = emotion_locked
        emotion = current_emotion

    return jsonify({"detection_active": True, "locked": locked,
                     "emotion": emotion, "faces": face_results})


@app.route("/status")
def status():
    with lock:
        if emotion_locked and current_emotion:
            return jsonify({"locked": True, "emotion": current_emotion.capitalize(), "song": song_links.get(current_emotion, "")})
        return jsonify({"locked": False})


@app.route("/reset")
def reset():
    global current_emotion, emotion_locked, detection_active
    with lock:
        current_emotion = None
        emotion_locked = False
        detection_active = True
        history.clear()
    return jsonify({"status": "reset"})


@app.route("/stop_detect")
def stop_detect():
    global detection_active
    with lock:
        detection_active = False
    return jsonify({"status": "stopped"})


@app.route("/resume_detect")
def resume_detect():
    global detection_active
    with lock:
        detection_active = True
        history.clear()
    return jsonify({"status": "resumed"})


if __name__ == "__main__":
    # host="0.0.0.0" so phones on the same WiFi can reach this server using
    # the laptop's LAN IP, e.g. https://192.168.1.15:5001
    #
    # HTTPS is required here: mobile browsers only allow camera access
    # (getUserMedia) on "secure contexts" -- https://, or 127.0.0.1/localhost.
    # A plain http://<lan-ip> page will be blocked from even showing the
    # camera permission prompt.
    #
    # If cert.pem/key.pem exist (e.g. generated via openssl), use them.
    # Otherwise fall back to Flask's "adhoc" SSL, which auto-generates a
    # temporary self-signed cert on the fly using pyOpenSSL -- no need for
    # the openssl CLI tool at all. Install with: pip install pyopenssl
    cert_path = os.path.join(os.path.dirname(__file__), "cert.pem")
    key_path = os.path.join(os.path.dirname(__file__), "key.pem")

    if os.path.exists(cert_path) and os.path.exists(key_path):
        ssl_ctx = (cert_path, key_path)
    else:
        ssl_ctx = "adhoc"
        print("No cert.pem/key.pem found -- using Flask's auto-generated 'adhoc' "
              "SSL cert instead (requires: pip install pyopenssl)")
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False, threaded=True)
    
    # app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False,
    #          threaded=True, ssl_context=ssl_ctx)