from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200


def validate_features(features):
    if features is None:
        return False, "Missing 'features' key."

    if not isinstance(features, list):
        return False, "'features' must be a list."

    if len(features) != 4:
        return False, "'features' must contain exactly 4 values."

    try:
        features = [float(value) for value in features]
    except (ValueError, TypeError):
        return False, "All feature values must be numeric."

    return True, features


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    features = data.get("features")

    is_valid, result = validate_features(features)

    if not is_valid:
        return jsonify({"error": result}), 400

    features_array = np.array(result).reshape(1, -1)

    predicted_class_index = model.predict(features_array)[0]
    probabilities = model.predict_proba(features_array)[0]

    predicted_class_name = target_names[predicted_class_index]

    probability_dict = {
        target_names[i]: float(probabilities[i])
        for i in range(len(target_names))
    }

    return jsonify({
        "predicted_class": predicted_class_name,
        "probabilities": probability_dict
    }), 200


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json()

    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    samples = data.get("samples")

    if samples is None:
        return jsonify({"error": "Missing 'samples' key."}), 400

    if not isinstance(samples, list):
        return jsonify({"error": "'samples' must be a list."}), 400

    if len(samples) == 0:
        return jsonify({"error": "'samples' must contain at least one sample."}), 400

    validated_samples = []

    for index, sample in enumerate(samples):
        is_valid, result = validate_features(sample)

        if not is_valid:
            return jsonify({
                "error": f"Invalid sample at index {index}: {result}"
            }), 400

        validated_samples.append(result)

    samples_array = np.array(validated_samples)

    predicted_class_indices = model.predict(samples_array)
    probabilities = model.predict_proba(samples_array)

    predictions = []

    for i, class_index in enumerate(predicted_class_indices):
        probability_dict = {
            target_names[j]: float(probabilities[i][j])
            for j in range(len(target_names))
        }

        predictions.append({
            "predicted_class": target_names[class_index],
            "probabilities": probability_dict
        })

    return jsonify({
        "predictions": predictions
    }), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)