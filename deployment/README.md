# Iris Classifier — API Documentation

## What the model does
A Random Forest classifier (100 decision trees) trained on the classic Iris dataset.
Given 4 flower measurements (sepal length, sepal width, petal length, petal width in cm),
it predicts the species — setosa, versicolor, or virginica — and returns per-class
probabilities alongside the predicted label.

## How to run

1. Install dependencies:
```bash
pip install flask joblib scikit-learn numpy
```

2. Make sure model.joblib and target_names.joblib exist (run Task 1 cells first).

3. Start the API:
```bash
python app.py
```
Server runs on http://localhost:5000

## API Specification

| Endpoint         | Method | Description                   |
|------------------|--------|-------------------------------|
| /health          | GET    | Liveness check                |
| /predict         | POST   | Single-sample prediction      |
| /predict_batch   | POST   | Multi-sample batch prediction |

### /health
- Method: GET
- Response: {"status": "healthy"}

### /predict
- Method: POST
- Request body:
  {"features": [5.1, 3.5, 1.4, 0.2]}
- Response:
  {
    "predicted_class": "setosa",
    "probabilities": {
      "setosa": 1.0,
      "versicolor": 0.0,
      "virginica": 0.0
    }
  }
- Error responses (400):
  - Missing features key:   {"error": "Missing 'features' key in request body."}
  - Wrong feature count:    {"error": "Expected 4 feature values, got N."}
  - Non-numeric values:     {"error": "All feature values must be numeric."}

### /predict_batch
- Method: POST
- Request body:
  {"samples": [[5.1,3.5,1.4,0.2], [6.7,3.0,5.2,2.3]]}
- Response:
  {
    "predictions": [
      {"predicted_class": "setosa",    "probabilities": {...}},
      {"predicted_class": "virginica", "probabilities": {...}}
    ]
  }

## Example requests

### curl
```bash
# Health check
curl http://localhost:5000/health

# Single prediction
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"features": [5.1, 3.5, 1.4, 0.2]}'

# Batch prediction
curl -X POST http://localhost:5000/predict_batch \
     -H "Content-Type: application/json" \
     -d '{"samples": [[5.1,3.5,1.4,0.2],[6.7,3.0,5.2,2.3]]}'
```

### Python requests
```python
import requests

# Single prediction
r = requests.post("http://localhost:5000/predict",
                  json={"features": [5.1, 3.5, 1.4, 0.2]})
print(r.json())

# Batch prediction
r = requests.post("http://localhost:5000/predict_batch",
                  json={"samples": [[5.1,3.5,1.4,0.2],[6.7,3.0,5.2,2.3]]})
print(r.json())
```
