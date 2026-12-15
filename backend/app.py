"""Flask API for the Food Freshness Analyzer.

POST /api/analyze   multipart form, field "image" -> JSON result
GET  /api/health    which mode the server is in (model or heuristic)

Run locally:
    flask --app app run --port 5000
In production (e.g. Railway, Render):
    gunicorn -w 2 -b 0.0.0.0:$PORT app:app
"""

from __future__ import annotations

import base64
import os

import cv2
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

from freshness.classifier import FreshnessClassifier, overlay

MAX_BYTES = 8 * 1024 * 1024
MAX_SIDE = 1600  # downscale huge phone photos before analysis

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
app.json.sort_keys = False  # keep probabilities in label order (Fresh, Aging, Spoiled)

# Only let your own frontend call the API from a browser. Comma-separated list,
# e.g. ALLOWED_ORIGINS=https://your-app.vercel.app,http://localhost:5173
origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
CORS(app, resources={r"/api/*": {"origins": origins}})

classifier = FreshnessClassifier()  # load the model once, not per request


def _error(msg: str, code: int):
    return jsonify({"error": msg}), code


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "mode": classifier.mode, "labels": classifier.labels})


@app.post("/api/analyze")
def analyze():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return _error("Send an image in the 'image' form field.", 400)

    data = np.frombuffer(file.read(), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)  # rejects anything that isn't a real image
    if bgr is None:
        return _error("Could not read that file as an image (JPEG, PNG or WebP).", 400)

    h, w = bgr.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

    result = classifier.analyze(bgr)
    ok, png = cv2.imencode(".jpg", overlay(bgr, result.dark_spots.mask), [cv2.IMWRITE_JPEG_QUALITY, 85])

    return jsonify({
        "label": result.label,
        "confidence": round(result.confidence, 4),
        "probabilities": result.probabilities,
        "mode": result.mode,
        "dark_spots": {
            "coverage": round(result.dark_spots.ratio, 4),
            "count": result.dark_spots.count,
        },
        "overlay": "data:image/jpeg;base64," + base64.b64encode(png.tobytes()).decode() if ok else None,
        "notes": result.notes,
    })


@app.errorhandler(413)
def too_large(_):
    return _error(f"Image is larger than {MAX_BYTES // (1024 * 1024)} MB.", 413)


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5000)), debug=True)
