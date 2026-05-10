# app.py
from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the model and target names at startup
# (It's best practice to load these once globally rather than inside the endpoint)
try:
    model = joblib.load("model.joblib")
    target_names = joblib.load("target_names.joblib")
except FileNotFoundError as e:
    print(f"Error loading artifacts: {e}. Make sure model.joblib and target_names.joblib exist.")
    exit(1)


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for load balancers and monitoring."""
    return jsonify({"status": "healthy"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """Endpoint to predict the class of a single sample."""
    data = request.get_json(silent=True)
    
    # 1. Check if 'features' key exists
    if not data or "features" not in data:
        return jsonify({"error": "Missing 'features' key in JSON body."}), 400
    
    features = data["features"]
    
    # 2 & 3. Check for exactly 4 numeric values
    if not isinstance(features, list):
        return jsonify({"error": "'features' must be a list."}), 400
        
    if len(features) != 4:
        return jsonify({"error": "Expected exactly 4 values in 'features'."}), 400
        
    if not all(isinstance(x, (int, float)) for x in features):
        return jsonify({"error": "All values in 'features' must be numeric."}), 400

    # Convert to 2D numpy array for the model
    features_array = np.array([features])
    
    # Get prediction and probabilities
    pred_idx = model.predict(features_array)[0]
    pred_probs = model.predict_proba(features_array)[0]
    
    # Map probabilities to class names
    probabilities = {
        target_names[i]: float(pred_probs[i]) 
        for i in range(len(target_names))
    }
    
    return jsonify({
        "predicted_class": target_names[pred_idx],
        "probabilities": probabilities
    }), 200


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """Endpoint to predict classes for multiple samples at once."""
    data = request.get_json(silent=True)
    
    if not data or "samples" not in data:
        return jsonify({"error": "Missing 'samples' key in JSON body."}), 400
        
    samples = data["samples"]
    
    if not isinstance(samples, list):
        return jsonify({"error": "'samples' must be a list of feature arrays."}), 400
        
    # Validate each sample in the batch
    for i, sample in enumerate(samples):
        if not isinstance(sample, list) or len(sample) != 4 or not all(isinstance(x, (int, float)) for x in sample):
            return jsonify({
                "error": f"Invalid sample at index {i}. Each sample must be a list of exactly 4 numeric values."
            }), 400
            
    # Convert batch to numpy array
    samples_array = np.array(samples)
    
    # Get predictions and probabilities for the whole batch
    pred_indices = model.predict(samples_array)
    pred_probs = model.predict_proba(samples_array)
    
    results = []
    for i in range(len(samples_array)):
        sample_probs = {
            target_names[j]: float(pred_probs[i][j]) 
            for j in range(len(target_names))
        }
        results.append({
            "predicted_class": target_names[pred_indices[i]],
            "probabilities": sample_probs
        })
        
    return jsonify({"predictions": results}), 200


if __name__ == "__main__":
    # Run the Flask app
    app.run(debug=True, port=5000)