from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model        = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True)
    if "features" not in body:
        return jsonify({"error": "Missing 'features' key in request body."}), 400
    features = body["features"]
    if len(features) != 4:
        return jsonify({"error": f"Expected 4 feature values, got {len(features)}."}), 400
    if not all(isinstance(v, (int, float)) for v in features):
        return jsonify({"error": "All feature values must be numeric."}), 400
    X        = np.array(features).reshape(1, -1)
    pred_idx = model.predict(X)[0]
    proba    = model.predict_proba(X)[0]
    probabilities = {name: round(float(p), 4) for name, p in zip(target_names, proba)}
    return jsonify({"predicted_class": target_names[pred_idx], "probabilities": probabilities}), 200

@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    body = request.get_json(force=True)
    if "samples" not in body:
        return jsonify({"error": "Missing 'samples' key in request body."}), 400
    samples = body["samples"]
    if not isinstance(samples, list) or len(samples) == 0:
        return jsonify({"error": "'samples' must be a non-empty list."}), 400
    for i, sample in enumerate(samples):
        if len(sample) != 4:
            return jsonify({"error": f"Sample {i} has {len(sample)} features; expected 4."}), 400
        if not all(isinstance(v, (int, float)) for v in sample):
            return jsonify({"error": f"Sample {i} contains non-numeric values."}), 400
    X         = np.array(samples)
    pred_idxs = model.predict(X)
    probas    = model.predict_proba(X)
    predictions = []
    for idx, proba in zip(pred_idxs, probas):
        predictions.append({
            "predicted_class": target_names[idx],
            "probabilities": {name: round(float(p), 4) for name, p in zip(target_names, proba)}
        })
    return jsonify({"predictions": predictions}), 200

if __name__ == "__main__":
    app.run(debug=True, port=5000)
