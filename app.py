from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # validation 1: key check
    if "features" not in data:
        return jsonify({"error": "Missing 'features' key"}), 400

    features = data["features"]

    # validation 2: length
    if len(features) != 4:
        return jsonify({"error": "Features must contain exactly 4 values"}), 400

    # validation 3: numeric check
    try:
        features = np.array(features, dtype=float)
    except:
        return jsonify({"error": "All features must be numeric"}), 400

    # prediction
    probs = model.predict_proba([features])[0]
    pred_class = target_names[np.argmax(probs)]

    return jsonify({
        "predicted_class": pred_class,
        "probabilities": {
            target_names[i]: float(probs[i]) for i in range(len(target_names))
        }
    })


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json()

    if "samples" not in data:
        return jsonify({"error": "Missing 'samples' key"}), 400

    samples = data["samples"]

    try:
        samples = np.array(samples, dtype=float)
    except:
        return jsonify({"error": "Invalid numeric values"}), 400

    if samples.shape[1] != 4:
        return jsonify({"error": "Each sample must have 4 features"}), 400

    preds = model.predict(samples)
    probs = model.predict_proba(samples)

    results = []
    for i in range(len(samples)):
        results.append({
            "predicted_class": target_names[preds[i]],
            "probabilities": {
                target_names[j]: float(probs[i][j]) for j in range(len(target_names))
            }
        })

    return jsonify(results)


if __name__ == "__main__":
    app.run(debug=True, port=5000)