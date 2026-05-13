from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model and target names
try:
    model = joblib.load("model.joblib")
    target_names = joblib.load("target_names.joblib")
except Exception as e:
    print(f"Error loading model artifacts: {e}")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    
    # 1. Validation
    if not data or "features" not in data:
        return jsonify({"error": "Missing 'features' key in request body"}), 400
    
    features = data["features"]
    
    if not isinstance(features, list) or len(features) != 4:
        return jsonify({"error": " 'features' must be a list of exactly 4 numeric values"}), 400
    
    try:
        features = [float(x) for x in features]
    except (ValueError, TypeError):
        return jsonify({"error": "All feature values must be numeric"}), 400
    
    # 2. Prediction
    features_array = np.array(features).reshape(1, -1)
    prediction = model.predict(features_array)[0]
    probabilities = model.predict_proba(features_array)[0]
    
    # 3. Format response
    response = {
        "predicted_class": target_names[prediction],
        "probabilities": {target_names[i]: float(probabilities[i]) for i in range(len(target_names))}
    }
    
    return jsonify(response), 200

@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json()
    
    if not data or "samples" not in data:
        return jsonify({"error": "Missing 'samples' key in request body"}), 400
    
    samples = data["samples"]
    
    if not isinstance(samples, list):
        return jsonify({"error": "'samples' must be a list of feature arrays"}), 400
    
    try:
        samples_array = np.array(samples)
        if samples_array.ndim != 2 or samples_array.shape[1] != 4:
            return jsonify({"error": "Each sample must be a list of 4 numeric values"}), 400
        
        predictions = model.predict(samples_array)
        probabilities = model.predict_proba(samples_array)
        
        results = []
        for i in range(len(predictions)):
            results.append({
                "predicted_class": target_names[predictions[i]],
                "probabilities": {target_names[j]: float(probabilities[i][j]) for j in range(len(target_names))}
            })
            
        return jsonify({"predictions": results}), 200
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)
