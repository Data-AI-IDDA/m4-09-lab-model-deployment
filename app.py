from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")

N_FEATURES=4

def validate_input(data):
    if not data:
        return "Request body is empty or not valid JSON"
 
    if "features" not in data:
        return "Missing 'features' field in request body"
 
    features = data["features"]
 
    if not isinstance(features, list):
        return "'features' must be a list of numbers"
 
    if len(features) != N_FEATURES:
        return f"Expected {N_FEATURES} features, got {len(features)}"
 
    for i, val in enumerate(features):
        if not isinstance(val, (int, float)):
            return f"Feature at index {i} is not a number: {val}"
 
    return None

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    error=validate_input(data)
    if error:
        return jsonify({"error": error}), 400
    try:
        features = np.array(data["features"]).reshape(1, -1)
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        

        return jsonify({
                "predicted_class": target_names[prediction],
                "prediction_index": int(prediction),
                "probabilities": {
                    name: round(float(prob), 4)
                    for name, prob in zip(target_names, probabilities)
                }
            })
 
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json()

    if "samples" not in data:
        return jsonify({"error": "Missing 'samples' field"}), 400

    samples = data["samples"]

    try:
        features = np.array(samples)
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)

        results = []
        for pred, probs in zip(predictions, probabilities):
            results.append({
                "predicted_class": target_names[pred],
                "probabilities": {
                    name: round(float(p), 4)
                    for name, p in zip(target_names, probs)
                }
            })

        return jsonify({"predictions": results})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)