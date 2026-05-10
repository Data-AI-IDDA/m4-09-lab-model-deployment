from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load artifacts once when server starts
model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    
    # Validation Logic
    if not data or "features" not in data:
        return jsonify({"error": "Missing 'features' key"}), 400
    
    features = data["features"]
    
    if not isinstance(features, list) or len(features) != 4:
        return jsonify({"error": "Features must be a list of 4 values"}), 400
        
    try:
        # Check for numeric types
        float_features = [float(x) for x in features]
    except (ValueError, TypeError):
        return jsonify({"error": "All features must be numeric"}), 400

    # Prediction
    features_arr = np.array(float_features).reshape(1, -1)
    class_idx = model.predict(features_arr)[0]
    probs = model.predict_proba(features_arr)[0]
    
    response = {
        "predicted_class": target_names[class_idx],
        "probabilities": {name: round(float(prob), 4) for name, prob in zip(target_names, probs)}
    }
    return jsonify(response)

@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json()
    if not data or "samples" not in data:
        return jsonify({"error": "Missing 'samples' key"}), 400
    
    samples = np.array(data["samples"])
    predictions = model.predict(samples)
    
    result = [target_names[idx] for idx in predictions]
    return jsonify({"predictions": result})

if __name__ == "__main__":
    app.run(debug=True, port=5000)