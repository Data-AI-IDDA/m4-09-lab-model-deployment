from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model and target names
model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    # Check if features key exists
    if not data or "features" not in data:
        return jsonify({
            "error": "Missing 'features' key"
        }), 400

    features = data["features"]

    # Check number of features
    if len(features) != 4:
        return jsonify({
            "error": "Features must contain exactly 4 values"
        }), 400

    # Check numeric values
    try:
        features = [float(x) for x in features]

    except ValueError:
        return jsonify({
            "error": "All feature values must be numeric"
        }), 400

    # Make prediction
    prediction = model.predict([features])[0]

    # Get probabilities
    probabilities = model.predict_proba([features])[0]

    response = {
        "predicted_class": target_names[prediction],
        "probabilities": {
            target_names[i]: float(probabilities[i])
            for i in range(len(target_names))
        }
    }

    return jsonify(response)


@app.route("/predict_batch", methods=["POST"])
def predict_batch():

    data = request.get_json()

    # Check samples key
    if not data or "samples" not in data:
        return jsonify({
            "error": "Missing 'samples' key"
        }), 400

    samples = data["samples"]

    validated_samples = []

    for sample in samples:

        # Check feature count
        if len(sample) != 4:
            return jsonify({
                "error": "Each sample must contain exactly 4 values"
            }), 400

        # Check numeric values
        try:
            validated_sample = [float(x) for x in sample]
            validated_samples.append(validated_sample)

        except ValueError:
            return jsonify({
                "error": "All feature values must be numeric"
            }), 400

    # Batch predictions
    predictions = model.predict(validated_samples)

    probabilities = model.predict_proba(validated_samples)

    results = []

    for i in range(len(predictions)):

        result = {
            "predicted_class": target_names[predictions[i]],
            "probabilities": {
                target_names[j]: float(probabilities[i][j])
                for j in range(len(target_names))
            }
        }

        results.append(result)

    return jsonify({
        "predictions": results
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)