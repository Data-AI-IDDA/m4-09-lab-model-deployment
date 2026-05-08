from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load the model and target names at startup
MODEL = joblib.load('model.joblib')
TARGET_NAMES = joblib.load('target_names.joblib')

@app.route('/health', methods=['GET'])
def health():
    # Basic health check endpoint
    return jsonify({"status": "healthy"}), 200

@app.route('/predict', methods=['POST'])
def predict():
    # 1. Get JSON data from request
    data = request.get_json()
    
    # 2. Validation logic
    if not data or 'features' not in data:
        return jsonify({"error": "Missing 'features' key in request body"}), 400
    
    features = data['features']
    
    # Check if features is a list and has exactly 4 elements
    if not isinstance(features, list) or len(features) != 4:
        return jsonify({"error": "Features must be a list of 4 numeric values"}), 400
    
    # Check if all values are numeric
    try:
        features = [float(x) for x in features]
    except (ValueError, TypeError):
        return jsonify({"error": "All feature values must be numeric"}), 400

    # 3. Model Prediction
    input_data = np.array(features).reshape(1, -1)
    
    prediction_idx = MODEL.predict(input_data)[0]
    prediction_name = TARGET_NAMES[prediction_idx]
    
    # Get probabilities for each class
    probabilities = MODEL.predict_proba(input_data)[0]
    prob_dict = {name: float(prob) for name, prob in zip(TARGET_NAMES, probabilities)}

    # 4. Return result
    return jsonify({
        "predicted_class": prediction_name,
        "probabilities": prob_dict
    }), 200

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    # 1. Get JSON data
    data = request.get_json()
    
    # 2. Validation logic for batch
    if not data or 'samples' not in data:
        return jsonify({"error": "Missing 'samples' key in request body"}), 400
    
    samples = data['samples']
    
    if not isinstance(samples, list):
        return jsonify({"error": "'samples' must be a list of feature arrays"}), 400

    try:
        # Convert to numpy array and validate shape
        input_data = np.array(samples, dtype=float)
        
        if input_data.ndim != 2 or input_data.shape[1] != 4:
            return jsonify({"error": "Each sample must contain exactly 4 numeric values"}), 400
            
        # 3. Batch Prediction
        predictions_idx = MODEL.predict(input_data)
        probabilities_batch = MODEL.predict_proba(input_data)
        
        # Format results for each sample
        results = []
        for idx, probs in zip(predictions_idx, probabilities_batch):
            results.append({
                "predicted_class": TARGET_NAMES[idx],
                "probabilities": {name: float(prob) for name, prob in zip(TARGET_NAMES, probs)}
            })
            
        return jsonify({"predictions": results}), 200

    except (ValueError, TypeError):
        return jsonify({"error": "Invalid data format: all values must be numeric"}), 400

if __name__ == '__main__':
    # Run the Flask app on localhost:5000
    app.run(debug=True, port=5000)