from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load artifacts
model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")

def validate_input(data):
    """Helper to validate iris feature input."""
    if "features" not in data:
        return False, "Missing 'features' key in request body."
    
    features = data["features"]
    if not isinstance(features, list) or len(features) != 4:
        return False, "Features must be a list of exactly 4 numeric values."
    
    if not all(isinstance(x, (int, float)) for x in features):
        return False, "All feature values must be numeric (int or float)."
    
    return True, None

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    
    # Validation
    is_valid, error_msg = validate_input(data)
    if not is_valid:
        return jsonify({"error": error_msg}), 400
    
    # Inference
    features = np.array(data["features"]).reshape(1, -1)
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    
    # Format Response
    response = {
        "predicted_class": target_names[prediction],
        "probabilities": {name: float(prob) for name, prob in zip(target_names, probabilities)}
    }
    return jsonify(response)

@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json()
    
    if "samples" not in data or not isinstance(data["samples"], list):
        return jsonify({"error": "Missing 'samples' key or samples is not a list."}), 400
    
    samples = np.array(data["samples"])
    
    # Simple check for shape
    if samples.shape[1] != 4:
        return jsonify({"error": f"Each sample must have 4 features. Found {samples.shape[1]}."}), 400

    predictions = model.predict(samples)
    results = [target_names[p] for p in predictions]
    
    return jsonify({"predictions": results})

if __name__ == "__main__":
    app.run(debug=True, port=5000)