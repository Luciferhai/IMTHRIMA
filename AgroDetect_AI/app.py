#!/usr/bin/env python3
# ============================================================
#  AgroDetect AI – Flask Web Application
#  Usage:  python app.py
#          Then open  http://127.0.0.1:5000
# ============================================================

import os
import uuid
import numpy as np
import tensorflow as tf
from flask import (Flask, request, render_template,
                   redirect, url_for, flash, jsonify)
from werkzeug.utils import secure_filename
from PIL import Image

from config import (
    FLASK_SECRET_KEY, UPLOAD_DIR, BEST_MODEL_PATH,
    MAX_CONTENT_LENGTH, ALLOWED_EXTENSIONS, CLASS_NAMES,
)
from utils import preprocess_pil_image


# ── Flask setup ───────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = FLASK_SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Load model once at startup ────────────────────────────────
MODEL = None

def load_model():
    global MODEL
    if os.path.isfile(BEST_MODEL_PATH):
        print(f"[App] Loading model: {BEST_MODEL_PATH}")
        MODEL = tf.keras.models.load_model(BEST_MODEL_PATH)
        print("[App] Model loaded successfully.")
    else:
        print(f"[App] WARNING – model not found at {BEST_MODEL_PATH}")
        print("[App] Run  python train.py  first, then restart the app.")


# ── Helpers ───────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return ("." in filename and
            filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS)


def predict_image(file_path: str, top_k: int = 5) -> list[dict]:
    """Run inference; return top-k predictions as a list of dicts."""
    if MODEL is None:
        return [{"class": "Model not loaded", "confidence": 0,
                 "plant": "", "disease": ""}]

    img   = Image.open(file_path)
    arr   = preprocess_pil_image(img)
    preds = MODEL.predict(arr, verbose=0)[0]

    top_k_idx = np.argsort(preds)[::-1][:top_k]
    results   = []
    for idx in top_k_idx:
        name  = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"class_{idx}"
        parts = name.split("___")
        plant   = parts[0].replace("_", " ")
        disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
        results.append({
            "class":      name,
            "plant":      plant,
            "disease":    disease,
            "confidence": round(float(preds[idx]) * 100, 2),
            "is_healthy": "healthy" in disease.lower(),
        })
    return results


# ── Routes ────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        flash("No file uploaded.")
        return redirect(url_for("index"))

    f = request.files["file"]
    if f.filename == "":
        flash("No file selected.")
        return redirect(url_for("index"))

    if not allowed_file(f.filename):
        flash(f"Unsupported file type. Allowed: {ALLOWED_EXTENSIONS}")
        return redirect(url_for("index"))

    ext      = f.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(UPLOAD_DIR, filename)
    f.save(filepath)

    results = predict_image(filepath, top_k=5)
    top     = results[0]

    return render_template(
        "result.html",
        filename=filename,
        top_prediction=top,
        all_predictions=results,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint for programmatic access."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    if not allowed_file(f.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    ext      = f.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(UPLOAD_DIR, filename)
    f.save(filepath)

    results = predict_image(filepath, top_k=5)
    return jsonify({
        "status":      "success",
        "image":       filename,
        "predictions": results,
    })


@app.route("/health")
def health():
    return jsonify({
        "status":       "ok",
        "model_loaded": MODEL is not None,
        "num_classes":  len(CLASS_NAMES),
    })


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    app.run(debug=True, host="0.0.0.0", port=5000)
