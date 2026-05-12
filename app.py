from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model and target names at startup
model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint — used by load balancers and monitoring tools."""
    return jsonify({"status": "healthy"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single-sample prediction endpoint.

    Expected JSON body:
        { "features": [sepal_length, sepal_width, petal_length, petal_width] }

    Returns:
        { "predicted_class": str, "probabilities": { class_name: float, ... } }
    """
    data = request.get_json(force=True, silent=True)

    # --- Input validation ---
    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    if "features" not in data:
        return jsonify({"error": "Missing required key: 'features'."}), 400

    features = data["features"]

    if not isinstance(features, list) or len(features) != 4:
        return jsonify({"error": "Key 'features' must be a list of exactly 4 values."}), 400

    for val in features:
        if not isinstance(val, (int, float)):
            return jsonify({"error": "All values in 'features' must be numeric (int or float)."}), 400

    # --- Inference ---
    sample = np.array(features).reshape(1, -1)
    pred_index = int(model.predict(sample)[0])
    pred_class = target_names[pred_index]
    proba = model.predict_proba(sample)[0]
    probabilities = {name: round(float(p), 4) for name, p in zip(target_names, proba)}

    return jsonify({
        "predicted_class": pred_class,
        "probabilities": probabilities
    }), 200


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction endpoint.

    Expected JSON body:
        { "samples": [[f1, f2, f3, f4], [f1, f2, f3, f4], ...] }

    Returns:
        { "predictions": [ { "predicted_class": str, "probabilities": {...} }, ... ] }
    """
    data = request.get_json(force=True, silent=True)

    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    if "samples" not in data:
        return jsonify({"error": "Missing required key: 'samples'."}), 400

    samples = data["samples"]

    if not isinstance(samples, list) or len(samples) == 0:
        return jsonify({"error": "Key 'samples' must be a non-empty list of feature arrays."}), 400

    validated = []
    for i, sample in enumerate(samples):
        if not isinstance(sample, list) or len(sample) != 4:
            return jsonify({"error": f"Sample at index {i} must be a list of exactly 4 values."}), 400
        for val in sample:
            if not isinstance(val, (int, float)):
                return jsonify({"error": f"Sample at index {i} contains non-numeric values."}), 400
        validated.append(sample)

    X = np.array(validated)
    pred_indices = model.predict(X).tolist()
    probas = model.predict_proba(X)

    results = []
    for idx, proba in zip(pred_indices, probas):
        results.append({
            "predicted_class": target_names[int(idx)],
            "probabilities": {name: round(float(p), 4) for name, p in zip(target_names, proba)}
        })

    return jsonify({"predictions": results}), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)
