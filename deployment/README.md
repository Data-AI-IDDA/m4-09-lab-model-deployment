# Iris Model Deployment

## Overview

This project deploys a trained machine learning model for Iris flower classification. The model uses four numeric input features — sepal length, sepal width, petal length, and petal width — and predicts one of three Iris species: `setosa`, `versicolor`, or `virginica`.

The trained model is a `RandomForestClassifier` saved with `joblib`. A Flask API is used to load the model and return predictions through HTTP endpoints.

---

## Project Files

The deployment folder should contain:

```text
deployment/
│
├── app.py
├── model.joblib
├── target_names.joblib
└── README.md
```

---

## How to Run the API

### 1. Install dependencies

```bash
pip install flask joblib numpy scikit-learn requests
```

### 2. Make sure the model files exist

The following files must be in the same folder as `app.py`:

```text
model.joblib
target_names.joblib
```

### 3. Start the Flask server

```bash
python app.py
```

The API should start at:

```text
http://localhost:5000
```

---

## API Endpoints

## 1. Health Check

### Endpoint

```http
GET /health
```

### Description

Checks whether the API is running.

### Example Response

```json
{
  "status": "healthy"
}
```

---

## 2. Single Prediction

### Endpoint

```http
POST /predict
```

### Description

Predicts the Iris species for one sample.

### Request Format

The request body must contain a `features` key with exactly 4 numeric values:

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

The values represent:

```text
[sepal length, sepal width, petal length, petal width]
```

### Example Response

```json
{
  "predicted_class": "setosa",
  "probabilities": {
    "setosa": 1.0,
    "versicolor": 0.0,
    "virginica": 0.0
  }
}
```

---

## 3. Batch Prediction

### Endpoint

```http
POST /predict_batch
```

### Description

Predicts Iris species for multiple samples in one request.

### Request Format

The request body must contain a `samples` key with a list of feature arrays:

```json
{
  "samples": [
    [5.1, 3.5, 1.4, 0.2],
    [6.2, 3.4, 5.4, 2.3],
    [5.9, 3.0, 5.1, 1.8]
  ]
}
```

### Example Response

```json
{
  "predictions": [
    {
      "predicted_class": "setosa",
      "probabilities": {
        "setosa": 1.0,
        "versicolor": 0.0,
        "virginica": 0.0
      }
    },
    {
      "predicted_class": "virginica",
      "probabilities": {
        "setosa": 0.0,
        "versicolor": 0.02,
        "virginica": 0.98
      }
    },
    {
      "predicted_class": "virginica",
      "probabilities": {
        "setosa": 0.0,
        "versicolor": 0.08,
        "virginica": 0.92
      }
    }
  ]
}
```

---

## Example Python Requests

### Health Check

```python
import requests

response = requests.get("http://localhost:5000/health")

print(response.status_code)
print(response.json())
```

### Single Prediction

```python
import requests

data = {
    "features": [5.1, 3.5, 1.4, 0.2]
}

response = requests.post(
    "http://localhost:5000/predict",
    json=data
)

print(response.status_code)
print(response.json())
```

### Batch Prediction

```python
import requests

data = {
    "samples": [
        [5.1, 3.5, 1.4, 0.2],
        [6.2, 3.4, 5.4, 2.3],
        [5.9, 3.0, 5.1, 1.8]
    ]
}

response = requests.post(
    "http://localhost:5000/predict_batch",
    json=data
)

print(response.status_code)
print(response.json())
```

---

## Error Handling

The API returns a `400` status code if the input is invalid.

Examples of invalid input:

### Missing `features` key

```json
{
  "wrong_key": [5.1, 3.5, 1.4, 0.2]
}
```

### Wrong number of features

```json
{
  "features": [5.1, 3.5, 1.4]
}
```

### Non-numeric values

```json
{
  "features": ["a", "b", "c", "d"]
}
```

Example error response:

```json
{
  "error": "All feature values must be numeric."
}
```

---

## Notes

This API is a simple deployment prototype. It uses Flask's built-in development server, which is useful for local testing but not suitable for production deployment. For production, the app should use a WSGI server such as Gunicorn, proper logging, environment variables, HTTPS, monitoring, and containerization.
