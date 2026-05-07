from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model and target names
model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")


# -----------------------------------
# HEALTH ENDPOINT
# -----------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200


# -----------------------------------
# PREDICT ENDPOINT
# -----------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    # Check if features key exists
    if "features" not in data:
        return jsonify({
            "error": "Missing 'features' key"
        }), 400

    features = data["features"]

    # Check length
    if len(features) != 4:
        return jsonify({
            "error": "Features must contain exactly 4 values"
        }), 400

    # Check numeric
    try:
        features = [float(x) for x in features]
    except:
        return jsonify({
            "error": "All feature values must be numeric"
        }), 400

    # Convert to numpy array
    features_array = np.array(features).reshape(1, -1)

    # Predict
    prediction = model.predict(features_array)[0]

    # Probabilities
    probs = model.predict_proba(features_array)[0]

    probabilities = {
        target_names[i]: float(probs[i])
        for i in range(len(target_names))
    }

    response = {
        "predicted_class": target_names[prediction],
        "probabilities": probabilities
    }

    return jsonify(response)


# -----------------------------------
# BATCH PREDICTION
# -----------------------------------

@app.route("/predict_batch", methods=["POST"])
def predict_batch():

    data = request.get_json()

    if "samples" not in data:
        return jsonify({
            "error": "Missing 'samples' key"
        }), 400

    samples = data["samples"]

    results = []

    for sample in samples:

        if len(sample) != 4:
            return jsonify({
                "error": "Each sample must contain exactly 4 values"
            }), 400

        try:
            sample = [float(x) for x in sample]
        except:
            return jsonify({
                "error": "All sample values must be numeric"
            }), 400

        sample_array = np.array(sample).reshape(1, -1)

        prediction = model.predict(sample_array)[0]

        probs = model.predict_proba(sample_array)[0]

        probabilities = {
            target_names[i]: float(probs[i])
            for i in range(len(target_names))
        }

        results.append({
            "predicted_class": target_names[prediction],
            "probabilities": probabilities
        })

    return jsonify({"predictions": results})


# -----------------------------------
# RUN APP
# -----------------------------------

if __name__ == "__main__":
    app.run(debug=True, port=5000)