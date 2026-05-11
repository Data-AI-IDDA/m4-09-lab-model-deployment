from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")


def _validate_features(features):
    if not isinstance(features, list) or len(features) != 4:
        return "features must be a list of exactly 4 values"
    for v in features:
        if not isinstance(v, (int, float)):
            return "all feature values must be numeric"
    return None


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"})


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(silent=True) or {}

    if "features" not in body:
        return jsonify({"error": "missing required key: features"}), 400

    error = _validate_features(body["features"])
    if error:
        return jsonify({"error": error}), 400

    features = np.array(body["features"]).reshape(1, -1)
    predicted_index = int(model.predict(features)[0])
    proba = model.predict_proba(features)[0]

    return jsonify({
        "predicted_class": target_names[predicted_index],
        "probabilities": {name: round(float(p), 4) for name, p in zip(target_names, proba)},
    })


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    body = request.get_json(silent=True) or {}

    if "samples" not in body:
        return jsonify({"error": "missing required key: samples"}), 400

    samples = body["samples"]
    if not isinstance(samples, list) or len(samples) == 0:
        return jsonify({"error": "samples must be a non-empty list"}), 400

    for i, sample in enumerate(samples):
        error = _validate_features(sample)
        if error:
            return jsonify({"error": f"sample {i}: {error}"}), 400

    X = np.array(samples)
    predicted_indices = model.predict(X)

    return jsonify({"predictions": [target_names[i] for i in predicted_indices]})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
