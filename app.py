from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model and target names at startup
model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single prediction endpoint.
    Expects JSON: {"features": [5.1, 3.5, 1.4, 0.2]}
    Returns: {"predicted_class": "setosa", "probabilities": {...}}
    """
    data = request.get_json(force=True)

    # --- Validation ---
    if "features" not in data:
        return jsonify({"error": "'features' key is missing from the request body."}), 400

    features = data["features"]

    if len(features) != 4:
        return jsonify({
            "error": f"'features' must contain exactly 4 values, got {len(features)}."
        }), 400

    if not all(isinstance(v, (int, float)) for v in features):
        return jsonify({
            "error": "All values in 'features' must be numeric (int or float)."
        }), 400

    # --- Prediction ---
    X = np.array(features).reshape(1, -1)
    pred_index = model.predict(X)[0]
    pred_class = target_names[pred_index]
    proba = model.predict_proba(X)[0]
    probabilities = {target_names[i]: round(float(p), 4) for i, p in enumerate(proba)}

    return jsonify({
        "predicted_class": pred_class,
        "probabilities": probabilities
    }), 200


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction endpoint.
    Expects JSON: {"samples": [[5.1, 3.5, 1.4, 0.2], [6.2, 2.9, 4.3, 1.3], ...]}
    Returns: {"predictions": [...]}
    """
    data = request.get_json(force=True)

    if "samples" not in data:
        return jsonify({"error": "'samples' key is missing from the request body."}), 400

    samples = data["samples"]

    if not isinstance(samples, list) or len(samples) == 0:
        return jsonify({"error": "'samples' must be a non-empty list of feature arrays."}), 400

    results = []
    for i, sample in enumerate(samples):
        if len(sample) != 4:
            return jsonify({
                "error": f"Sample at index {i} must have exactly 4 features, got {len(sample)}."
            }), 400
        if not all(isinstance(v, (int, float)) for v in sample):
            return jsonify({
                "error": f"Sample at index {i} contains non-numeric values."
            }), 400

    X = np.array(samples)
    pred_indices = model.predict(X)
    probas = model.predict_proba(X)

    for pred_index, proba in zip(pred_indices, probas):
        pred_class = target_names[pred_index]
        probabilities = {target_names[i]: round(float(p), 4) for i, p in enumerate(proba)}
        results.append({
            "predicted_class": pred_class,
            "probabilities": probabilities
        })

    return jsonify({"predictions": results}), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)