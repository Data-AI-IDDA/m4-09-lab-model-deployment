"""
app.py — Flask REST API for Iris species prediction.

Endpoints:
    GET  /health          — liveness check
    POST /predict         — single sample prediction
    POST /predict_batch   — multi-sample batch prediction

Usage:
    python app.py
"""

from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load model artifacts once at startup (not on every request)
# ---------------------------------------------------------------------------
model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")

EXPECTED_FEATURES = 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def validate_features(features):
    """
    Validate a single feature list.

    Returns (features_array, error_message).
    If valid, error_message is None.
    If invalid, features_array is None and error_message describes the problem.
    """
    if not isinstance(features, list):
        return None, "'features' must be a JSON array."

    if len(features) != EXPECTED_FEATURES:
        return None, (
            f"Expected exactly {EXPECTED_FEATURES} features "
            f"(sepal length, sepal width, petal length, petal width), "
            f"but received {len(features)}."
        )

    try:
        arr = np.array(features, dtype=float)
    except (ValueError, TypeError):
        return None, (
            f"All feature values must be numeric. "
            f"Received: {features}"
        )

    return arr, None


def predict_single(arr):
    """
    Run inference on a (4,) numpy array.
    Returns a dict with predicted_class and probabilities.
    """
    sample = arr.reshape(1, -1)
    pred_idx = model.predict(sample)[0]
    proba = model.predict_proba(sample)[0]

    probabilities = {
        name: round(float(p), 6)
        for name, p in zip(target_names, proba)
    }

    return {
        "predicted_class": str(target_names[pred_idx]),
        "probabilities": probabilities,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    """
    Liveness endpoint.
    Used by load balancers and monitoring tools to verify the service is up.
    """
    return jsonify({"status": "healthy"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single sample prediction.

    Request body (JSON):
        {
            "features": [sepal_length, sepal_width, petal_length, petal_width]
        }

    Response (200 JSON):
        {
            "predicted_class": "setosa",
            "probabilities": {"setosa": 0.97, "versicolor": 0.02, "virginica": 0.01}
        }

    Error response (400 JSON):
        {
            "error": "<description of the problem>"
        }
    """
    body = request.get_json(silent=True)

    # Check that body is valid JSON
    if body is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    # Check that 'features' key exists
    if "features" not in body:
        return jsonify({
            "error": "Missing required key 'features'. "
                     "Send a JSON body like: {\"features\": [5.1, 3.5, 1.4, 0.2]}"
        }), 400

    arr, err = validate_features(body["features"])
    if err:
        return jsonify({"error": err}), 400

    result = predict_single(arr)
    return jsonify(result), 200


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction — run inference on multiple samples in a single request.

    Request body (JSON):
        {
            "samples": [
                [5.1, 3.5, 1.4, 0.2],
                [6.7, 3.0, 5.2, 2.3],
                ...
            ]
        }

    Response (200 JSON):
        {
            "predictions": [
                {"predicted_class": "setosa",    "probabilities": {...}},
                {"predicted_class": "virginica", "probabilities": {...}},
                ...
            ],
            "count": 2
        }

    Error response (400 JSON):
        {
            "error": "<description>",
            "failed_index": <int>   (index of the first invalid sample, if applicable)
        }
    """
    body = request.get_json(silent=True)

    if body is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    if "samples" not in body:
        return jsonify({
            "error": "Missing required key 'samples'. "
                     "Send a JSON body like: {\"samples\": [[5.1, 3.5, 1.4, 0.2], ...]}"
        }), 400

    samples = body["samples"]
    if not isinstance(samples, list) or len(samples) == 0:
        return jsonify({"error": "'samples' must be a non-empty JSON array."}), 400

    # Validate all samples before running any inference
    validated = []
    for i, sample in enumerate(samples):
        arr, err = validate_features(sample)
        if err:
            return jsonify({
                "error": f"Invalid sample at index {i}: {err}",
                "failed_index": i
            }), 400
        validated.append(arr)

    # Batch inference (stack into a 2-D array for efficiency)
    X_batch = np.vstack(validated)
    pred_indices = model.predict(X_batch)
    probas = model.predict_proba(X_batch)

    predictions = []
    for pred_idx, proba in zip(pred_indices, probas):
        predictions.append({
            "predicted_class": str(target_names[pred_idx]),
            "probabilities": {
                name: round(float(p), 6)
                for name, p in zip(target_names, proba)
            }
        })

    return jsonify({"predictions": predictions, "count": len(predictions)}), 200


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, port=5000)
