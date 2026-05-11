"""Iris classifier — Flask deployment.

Endpoints:
    GET  /health           – liveness probe
    POST /predict          – single sample, 4 numeric features
    POST /predict_batch    – list of samples, each 4 numeric features

Run:
    python app.py
"""
from __future__ import annotations

import os
from numbers import Real

import joblib
import numpy as np
from flask import Flask, jsonify, request

# ---------------------------------------------------------------------------
# Load artifacts once at import-time so each request is cheap.
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.joblib")
NAMES_PATH = os.path.join(HERE, "target_names.joblib")

model = joblib.load(MODEL_PATH)
target_names = joblib.load(NAMES_PATH)         # e.g. array(['setosa', 'versicolor', 'virginica'])

N_FEATURES = 4
FEATURE_ORDER = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_number(x) -> bool:
    """True for ints/floats but NOT for bools (which are Real in Python)."""
    return isinstance(x, Real) and not isinstance(x, bool)


def _validate_features(features, *, n_features: int = N_FEATURES) -> tuple[np.ndarray | None, str | None]:
    """Return (array, None) on success, (None, error_message) on failure."""
    if not isinstance(features, list):
        return None, f"'features' must be a list, got {type(features).__name__}."
    if len(features) != n_features:
        return None, f"Expected {n_features} features, got {len(features)}."
    if not all(_is_number(v) for v in features):
        return None, "All feature values must be numeric (int or float)."
    return np.asarray(features, dtype=float).reshape(1, -1), None


def _predict_one(arr: np.ndarray) -> dict:
    """Predict a single 2-D array of shape (1, n_features)."""
    pred_idx = int(model.predict(arr)[0])
    proba = model.predict_proba(arr)[0]
    return {
        "predicted_class": str(target_names[pred_idx]),
        "probabilities":   {str(name): float(p) for name, p in zip(target_names, proba)},
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400
    if "features" not in payload:
        return jsonify({"error": "Missing required key 'features'."}), 400

    arr, err = _validate_features(payload["features"])
    if err is not None:
        return jsonify({"error": err}), 400

    return jsonify(_predict_one(arr)), 200


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400
    if "samples" not in payload:
        return jsonify({"error": "Missing required key 'samples'."}), 400

    samples = payload["samples"]
    if not isinstance(samples, list) or len(samples) == 0:
        return jsonify({"error": "'samples' must be a non-empty list of feature arrays."}), 400

    # Validate every row before predicting — fail fast with a clear pointer.
    rows = []
    for i, s in enumerate(samples):
        arr, err = _validate_features(s)
        if err is not None:
            return jsonify({"error": f"Sample at index {i}: {err}"}), 400
        rows.append(arr[0])

    X = np.vstack(rows)
    pred_idx = model.predict(X)
    proba = model.predict_proba(X)

    predictions = [
        {
            "predicted_class": str(target_names[int(p)]),
            "probabilities":   {str(name): float(pr) for name, pr in zip(target_names, proba[i])},
        }
        for i, p in enumerate(pred_idx)
    ]
    return jsonify({"predictions": predictions, "count": len(predictions)}), 200


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # use_reloader=False so the dev server runs in a single process — friendlier
    # to subprocess management during automated testing. For local dev you can
    # drop the use_reloader flag and Flask will auto-reload on file changes.
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
