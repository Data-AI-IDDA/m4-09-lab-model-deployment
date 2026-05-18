# Deployed Iris Classifier API

This deployment exposes a Flask-based REST API for a scikit-learn classifier trained on the Iris dataset. The service accepts numeric flower feature values and returns the predicted Iris species along with class probabilities.

## What the model does

The deployed model is a trained classifier that predicts Iris flower species based on four numeric input features: sepal length, sepal width, petal length, and petal width. It returns a human-readable species label and the probability distribution across all Iris classes for each request.

## How to run

1. Open a terminal in the repository root:

```bash
cd c:\Users\aysum\m4-09-lab-model-deployment
```

2. Install required Python packages if not already installed:

```bash
pip install flask joblib numpy
```

3. Start the Flask API:

```bash
python app.py
```

4. The service will listen on:

```text
http://localhost:5000
```

## API specification

### `GET /health`

- Purpose: Check if the service is running.
- Request: No body required.
- Response: JSON with service status.
- Response code: `200`

Example response:

```json
{
  "status": "healthy"
}
```

### `POST /predict`

- Purpose: Predict one Iris sample.
- Request body: JSON object with a `features` key.
- Required fields:
  - `features`: array of exactly 4 numeric values.
- Response: predicted class and probability scores.
- Response code: `200` on success, `400` on invalid input.

Request format:

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

Success response format:

```json
{
  "predicted_class": "setosa",
  "probabilities": {
    "setosa": 0.9999,
    "versicolor": 0.0001,
    "virginica": 0.0
  }
}
```

### `POST /predict_batch`

- Purpose: Predict multiple Iris samples in one request.
- Request body: JSON object with a `samples` key.
- Required fields:
  - `samples`: non-empty list of samples, each sample is an array of exactly 4 numeric values.
- Response: array of prediction results.
- Response code: `200` on success, `400` on invalid input.

Request format:

```json
{
  "samples": [
    [5.1, 3.5, 1.4, 0.2],
    [6.0, 2.9, 4.5, 1.5]
  ]
}
```

Success response format:

```json
{
  "predictions": [
    {
      "predicted_class": "setosa",
      "probabilities": {
        "setosa": 0.9999,
        "versicolor": 0.0001,
        "virginica": 0.0
      }
    },
    {
      "predicted_class": "versicolor",
      "probabilities": {
        "setosa": 0.0,
        "versicolor": 0.9876,
        "virginica": 0.0124
      }
    }
  ]
}
```

## Example requests

### Curl examples

Health check:

```bash
curl http://localhost:5000/health
```

Single prediction:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

Batch prediction:

```bash
curl -X POST http://localhost:5000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{"samples": [[5.1, 3.5, 1.4, 0.2], [6.0, 2.9, 4.5, 1.5]]}'
```

### Python `requests` examples

```python
import requests

base_url = "http://localhost:5000"

health = requests.get(f"{base_url}/health")
print(health.json())

single = requests.post(
    f"{base_url}/predict",
    json={"features": [5.1, 3.5, 1.4, 0.2]}
)
print(single.json())

batch = requests.post(
    f"{base_url}/predict_batch",
    json={"samples": [[5.1, 3.5, 1.4, 0.2], [6.0, 2.9, 4.5, 1.5]]}
)
print(batch.json())
```

## Notes

- The API validates input and returns descriptive `400` errors when required fields are missing or malformed.
- The model uses saved artifacts from `model.joblib` and `target_names.joblib`.
