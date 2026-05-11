from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model and target names
model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")

N_FEATURES = 4


@app.route("/health", methods=["GET"])
def health():
    # Return a simple health check response
    return jsonify({"status": "healthy"}), 200


def validate_single_input(data):
    # Check if the request body is valid JSON
    if data is None:
        return "Request body must be valid JSON."

    # Check if the features key exists
    if "features" not in data:
        return "Missing 'features' key in request body."

    features = data["features"]

    # Check if features is a list
    if not isinstance(features, list):
        return "'features' must be a list."

    # Check if exactly 4 feature values are provided
    if len(features) != N_FEATURES:
        return f"'features' must contain exactly {N_FEATURES} values."

    # Check if all feature values are numeric
    for value in features:
        if not isinstance(value, (int, float)):
            return "All feature values must be numeric."

    return None


def validate_batch_input(data):
    # Check if the request body is valid JSON
    if data is None:
        return "Request body must be valid JSON."

    # Check if the samples key exists
    if "samples" not in data:
        return "Missing 'samples' key in request body."

    samples = data["samples"]

    # Check if samples is a list
    if not isinstance(samples, list):
        return "'samples' must be a list."

    # Check if at least one sample is provided
    if len(samples) == 0:
        return "'samples' must contain at least one sample."

    # Validate each sample inside the batch
    for index, sample in enumerate(samples):
        if not isinstance(sample, list):
            return f"Sample at index {index} must be a list."

        if len(sample) != N_FEATURES:
            return f"Sample at index {index} must contain exactly {N_FEATURES} values."

        for value in sample:
            if not isinstance(value, (int, float)):
                return f"All values in sample at index {index} must be numeric."

    return None


@app.route("/predict", methods=["POST"])
def predict():
    # Read JSON data from the request
    data = request.get_json(silent=True)

    # Validate the request input
    error = validate_single_input(data)
    if error:
        return jsonify({"error": error}), 400

    # Convert the input list into a 2D NumPy array
    features = np.array(data["features"]).reshape(1, -1)

    # Make prediction
    prediction_index = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    # Convert probabilities into a readable dictionary
    probability_dict = {
        str(target_names[i]): round(float(probabilities[i]), 4)
        for i in range(len(target_names))
    }

    # Return the prediction result
    return jsonify({
        "predicted_class": str(target_names[prediction_index]),
        "probabilities": probability_dict
    }), 200


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    # Read JSON data from the request
    data = request.get_json(silent=True)

    # Validate the batch request input
    error = validate_batch_input(data)
    if error:
        return jsonify({"error": error}), 400

    # Convert the list of samples into a NumPy array
    samples = np.array(data["samples"])

    # Make predictions for all samples
    prediction_indexes = model.predict(samples)
    probabilities = model.predict_proba(samples)

    results = []

    # Build one result object for each sample
    for prediction_index, probability_values in zip(prediction_indexes, probabilities):
        probability_dict = {
            str(target_names[i]): round(float(probability_values[i]), 4)
            for i in range(len(target_names))
        }

        results.append({
            "predicted_class": str(target_names[prediction_index]),
            "probabilities": probability_dict
        })

    # Return all batch prediction results
    return jsonify({
        "predictions": results
    }), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)