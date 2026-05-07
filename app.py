
"""
### Task 2: Build a Flask API

Create a file called **`app.py`** with the following structure:

1. **`/health` endpoint** (GET): Returns `{"status": "healthy"}` with a 200 status code. This is used by load balancers and monitoring tools to check if the service is alive.

2. **`/predict` endpoint** (POST): Accepts a JSON body with a `features` key containing a list of 4 numeric values (sepal length, sepal width, petal length, petal width).
   - Load the model and target names from the `.joblib` files.
   - Validate the input:
     - Check that the `features` key exists.
     - Check that it contains exactly 4 values.
     - Check that all values are numeric.
     - Return a 400 error with a descriptive message if validation fails.
   - Return a JSON response with `predicted_class` (string name) and `probabilities` (dict mapping class names to probabilities).

3. **`/predict_batch` endpoint** (POST): Accepts a JSON body with a `samples` key containing a list of feature arrays. Returns predictions for all samples in a single response.

4. Run the app with `app.run(debug=True, port=5000)`.

Here's a skeleton to get you started:

```python
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.joblib")
target_names = joblib.load("target_names.joblib")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"})

# Implement /predict and /predict_batch below

if __name__ == "__main__":
    app.run(debug=True, port=5000)
"""




from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load('model.joblib')
target_names = joblib.load('target_names.joblib')

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if "features" not in data:
        return jsonify({
            "error": "Missing 'features' key"
        }), 400
    
    features = data["features"]

    if len(features) != 4:
        return jsonify({
            "error": "Features must contain exactly 4 values"
        }), 400
    
    if not all(isinstance(x, (int, float)) for x in features):
        return jsonify({
            "error": "All feature values must be numeric"
        }), 400
    
    features_array = np.array([features])
    prediction = model.predict(features_array)
    predicted_class = target_names[prediction[0]]
    probabilities = model.predict_proba(features_array)[0]
    probability_dict = {
    target_names[i]: float(probabilities[i])
    for i in range(len(target_names))
    }

    return jsonify({
        "predicted_class": predicted_class,
        "probabilities": probability_dict
    })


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

        if not all(isinstance(x, (int, float)) for x in sample):
            return jsonify({
                "error": "All sample values must be numeric"
            }), 400

        sample_array = np.array([sample])

        prediction = model.predict(sample_array)

        predicted_class = target_names[prediction[0]]

        probabilities = model.predict_proba(sample_array)[0]

        probability_dict = {
            target_names[i]: float(probabilities[i])
            for i in range(len(target_names))
        }

        results.append({
            "predicted_class": predicted_class,
            "probabilities": probability_dict
        })

    return jsonify({
        "predictions": results
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)