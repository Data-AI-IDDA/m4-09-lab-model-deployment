from pathlib import Path

from flask import Flask, request, jsonify
import joblib
import numpy as np


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.joblib"
TARGET_NAMES_PATH = BASE_DIR / "target_names.joblib"

app = Flask(__name__)

model = joblib.load(MODEL_PATH)
target_names = joblib.load(TARGET_NAMES_PATH)


def validate_features(features):
    """
    Validate a single Iris feature vector.

    Expected format:
    [sepal length, sepal width, petal length, petal width]
    """

    if features is None:
        return False, "Missing 'features' key."

    if not isinstance(features, list):
        return False, "'features' must be a list."

    if len(features) != 4:
        return False, f"Expected 4 features, got {len(features)}."

    try:
        features_array = np.array(features, dtype=float)
    except ValueError:
        return False, "All feature values must be numeric."

    return True, features_array


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    features = data.get("features")

    is_valid, result = validate_features(features)

    if not is_valid:
        return jsonify({"error": result}), 400

    features_array = result.reshape(1, -1)

    prediction_index = int(model.predict(features_array)[0])
    probabilities_array = model.predict_proba(features_array)[0]

    probabilities = {
        str(class_name): float(probability)
        for class_name, probability in zip(target_names, probabilities_array)
    }

    response = {
        "predicted_class": str(target_names[prediction_index]),
        "prediction_index": prediction_index,
        "probabilities": probabilities
    }

    return jsonify(response), 200


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json()

    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    samples = data.get("samples")

    if samples is None:
        return jsonify({"error": "Missing 'samples' key."}), 400

    if not isinstance(samples, list):
        return jsonify({"error": "'samples' must be a list of feature arrays."}), 400

    validated_samples = []

    for index, features in enumerate(samples):
        is_valid, result = validate_features(features)

        if not is_valid:
            return jsonify({
                "error": f"Invalid sample at index {index}: {result}"
            }), 400

        validated_samples.append(result)

    X_batch = np.array(validated_samples, dtype=float)

    prediction_indices = model.predict(X_batch)
    probabilities_batch = model.predict_proba(X_batch)

    predictions = []

    for prediction_index, probabilities_array in zip(prediction_indices, probabilities_batch):
        prediction_index = int(prediction_index)

        probabilities = {
            str(class_name): float(probability)
            for class_name, probability in zip(target_names, probabilities_array)
        }

        predictions.append({
            "predicted_class": str(target_names[prediction_index]),
            "prediction_index": prediction_index,
            "probabilities": probabilities
        })

    return jsonify({"predictions": predictions}), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)