from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.joblib")
 
FEATURE_NAMES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]
TARGET_NAMES = ["setosa", "versicolor", "virginica"]
 
 
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if data is None:
        return jsonify({
            "error": "Request body must be valid JSON"
        }), 400

    if "features" not in data:
        return jsonify({
            "error": "Missing 'features' key"
        }), 400

    features = data["features"]

    if not isinstance(features, list):
        return jsonify({
            "error": "'features' must be a list"
        }), 400

    if len(features) != 4:
        return jsonify({
            "error": "'features' must contain exactly 4 values"
        }), 400

    for value in features:
        if not isinstance(value, (int, float)):
            return jsonify({
                "error": "All feature values must be numeric"
            }), 400
 
    features = np.array(features).reshape(1, -1)
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    probability_dict = {
        class_name: round(float(prob), 4)
        for class_name, prob in zip(TARGET_NAMES, probabilities)
    }
 
    return jsonify({
        "predicted_class": TARGET_NAMES[prediction],
        "probabilities": probability_dict
    })

@app.route("/predict_batch", methods=["POST"])
def predict_batch():

    data = request.get_json()

    # Validate JSON body
    if data is None:
        return jsonify({
            "error": "Request body must be valid JSON"
        }), 400

    # Check samples key exists
    if "samples" not in data:
        return jsonify({
            "error": "Missing 'samples' key"
        }), 400

    samples = data["samples"]

    # Check samples is a list
    if not isinstance(samples, list):
        return jsonify({
            "error": "'samples' must be a list"
        }), 400

    # Check not empty
    if len(samples) == 0:
        return jsonify({
            "error": "'samples' cannot be empty"
        }), 400

    # Validate each sample
    for i, sample in enumerate(samples):

        # Each sample must be a list
        if not isinstance(sample, list):
            return jsonify({
                "error": f"Sample at index {i} must be a list"
            }), 400

        # Must contain exactly 4 features
        if len(sample) != 4:
            return jsonify({
                "error": f"Sample at index {i} must contain exactly 4 values"
            }), 400

        # All values must be numeric
        for value in sample:
            if not isinstance(value, (int, float)):
                return jsonify({
                    "error": f"All feature values in sample {i} must be numeric"
                }), 400

    # Convert to numpy array
    samples_array = np.array(samples)

    # Predict
    predictions = model.predict(samples_array)
    probabilities = model.predict_proba(samples_array)

    results = []

    for pred, probs in zip(predictions, probabilities):

        probability_dict = {
            class_name: round(float(prob), 4)
            for class_name, prob in zip(TARGET_NAMES, probs)
        }

        results.append({
            "predicted_class": TARGET_NAMES[pred],
            "probabilities": probability_dict
        })

    return jsonify({
        "predictions": results
    }), 200
 
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
