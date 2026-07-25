"""
app.py
------
Flask API for the linguistic fingerprinting demo.

Endpoints:
    GET  /api/authors   -> list of known author profiles the model was trained on
    POST /api/predict    -> {"text": "..."} => predicted author + confidence
                             + interpretable stylometric features + z-scores
                             (z-scores drive the fingerprint visualization).
    GET  /api/health     -> simple liveness check

Run with:
    python app.py
Then open frontend/index.html (e.g. via VS Code's Live Server extension).
"""

import os
import joblib
import numpy as np
from flask import Flask, request, jsonify

from feature_extraction import stylometric_features, DISPLAY_FEATURES

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
STATS_PATH = os.path.join(BASE_DIR, "dataset_stats.pkl")
AUTHORS_PATH = os.path.join(BASE_DIR, "authors.pkl")

app = Flask(__name__)

# --- Minimal manual CORS support (avoids needing the flask-cors package) ---
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


# --- Load model artifacts once at startup -----------------------------------
def load_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(STATS_PATH)):
        raise RuntimeError(
            "Model files not found. Run `python train_model.py` first "
            "to train and save model.pkl / dataset_stats.pkl."
        )
    model = joblib.load(MODEL_PATH)
    stats = joblib.load(STATS_PATH)
    authors = joblib.load(AUTHORS_PATH)
    return model, stats, authors


model, dataset_stats, authors = load_artifacts()

# Friendly display names for the fictional author profiles used in this demo
DISPLAY_NAMES = {
    "author_vance": "J. Vance — Colloquial Storyteller",
    "author_whitfield": "E. Whitfield — Formal Victorian Narrator",
    "author_reyes": "M. Reyes — Hard-boiled Noir Detective",
    "author_ashworth": "C. Ashworth — Gothic Dramatist",
}


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "authors_loaded": len(authors)})


@app.route("/api/authors", methods=["GET"])
def get_authors():
    return jsonify({
        "authors": [
            {"id": a, "name": DISPLAY_NAMES.get(a, a)} for a in authors
        ]
    })


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return "", 204

    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if len(text.split()) < 20:
        return jsonify({
            "error": "Please provide at least ~20 words of text for a reliable analysis."
        }), 400

    # --- Prediction -----------------------------------------------------
    probs = model.predict_proba([text])[0]
    classes = model.classes_
    order = np.argsort(probs)[::-1]

    ranked = [
        {
            "author_id": classes[i],
            "author_name": DISPLAY_NAMES.get(classes[i], classes[i]),
            "confidence": round(float(probs[i]) * 100, 1),
        }
        for i in order
    ]

    top = ranked[0]

    # --- Interpretable features + z-scores vs. training population ------
    feats = stylometric_features(text)
    feature_names = dataset_stats["feature_names"]
    mean = dataset_stats["mean"]
    std = dataset_stats["std"]

    z_scores = {}
    for i, name in enumerate(feature_names):
        val = feats.get(name, 0.0)
        z_scores[name] = round(float((val - mean[i]) / std[i]), 2)

    display_features = [
        {
            "key": name,
            "label": name.replace("_", " "),
            "value": round(feats.get(name, 0.0), 2),
            "z_score": z_scores.get(name, 0.0),
        }
        for name in DISPLAY_FEATURES
    ]

    return jsonify({
        "prediction": top,
        "all_scores": ranked,
        "features": display_features,
        "fingerprint": z_scores,  # full vector, used for the radial diagram
        "word_count": len(text.split()),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
