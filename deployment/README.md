# Iris Classification API

## Overview

This project provides a Flask-based Machine Learning API for classifying Iris flowers using a Random Forest classifier.

The model was trained using the Iris dataset from scikit-learn and predicts the flower species based on four flower measurements:

- sepal length
- sepal width
- petal length
- petal width

The API returns:
- predicted flower class
- prediction probabilities for all classes

The trained model and target labels are serialized using Joblib and loaded by the Flask application during startup.

---

# Technologies Used

- Python
- Flask
- scikit-learn
- NumPy
- Joblib
- Requests

---

# Project Structure

```text
project/

│── app.py
│── model.joblib
│── target_names.joblib
│── deployment/
│     └── README.md
```

---

# Installation

Install the required dependencies:

```bash
pip install flask scikit-learn numpy joblib requests
```

---

# Running the Application

Start the Flask server:

```bash
python app.py
```

If the application starts successfully, you should see:

```text
* Running on http://127.0.0.1:5000
```

---

# API Base URL

```text
http://127.0.0.1:5000
```

---

# API Specification

# 1. Health Check Endpoint

## Endpoint

```text
GET /health
```

## Description

Checks whether the API service is running correctly.

## Example Request

```bash
curl http://127.0.0.1:5000/health
```

## Example Response

```json
{
  "status": "healthy"
}
```

---

# 2. Single Prediction Endpoint

## Endpoint

```text
POST /predict
```

## Description

Predicts the Iris flower species for a single sample.

---

## Request Body

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

---

## Input Rules

- `features` key must exist
- exactly 4 feature values must be provided
- all feature values must be numeric

Feature order:

1. sepal length
2. sepal width
3. petal length
4. petal width

---

## Example Request (curl)

```bash
curl -X POST http://127.0.0.1:5000/predict \
-H "Content-Type: application/json" \
-d '{"features":[5.1,3.5,1.4,0.2]}'
```

---

## Example Request (Python)

```python
import requests

sample = {
    "features": [5.1, 3.5, 1.4, 0.2]
}

response = requests.post(
    "http://127.0.0.1:5000/predict",
    json=sample
)

print(response.json())
```

---

## Example Response

```json
{
  "predicted_class": "setosa",
  "probabilities": {
    "setosa": 0.99,
    "versicolor": 0.01,
    "virginica": 0.0
  }
}
```

---

# 3. Batch Prediction Endpoint

## Endpoint

```text
POST /predict_batch
```

## Description

Predicts classes for multiple Iris flower samples in a single request.

---

## Request Body

```json
{
  "samples": [
    [5.1, 3.5, 1.4, 0.2],
    [6.2, 2.9, 4.3, 1.3],
    [6.5, 3.0, 5.2, 2.0]
  ]
}
```

---

## Example Request (curl)

```bash
curl -X POST http://127.0.0.1:5000/predict_batch \
-H "Content-Type: application/json" \
-d '{"samples":[[5.1,3.5,1.4,0.2],[6.2,2.9,4.3,1.3],[6.5,3.0,5.2,2.0]]}'
```

---

## Example Response

```json
{
  "predictions": [
    {
      "predicted_class": "setosa",
      "probabilities": {
        "setosa": 0.99,
        "versicolor": 0.01,
        "virginica": 0.0
      }
    },
    {
      "predicted_class": "versicolor",
      "probabilities": {
        "setosa": 0.01,
        "versicolor": 0.95,
        "virginica": 0.04
      }
    }
  ]
}
```

---

# Error Handling

The API validates incoming requests and returns HTTP 400 errors for invalid input.

---

## Example Error Cases

### Missing `features` key

```json
{
  "data": [1,2,3,4]
}
```

Response:

```json
{
  "error": "Missing 'features' key"
}
```

---

### Incorrect number of features

```json
{
  "features": [5.1, 3.5, 1.4]
}
```

Response:

```json
{
  "error": "Features must contain exactly 4 values"
}
```

---

### Non-numeric values

```json
{
  "features": ["a", "b", "c", "d"]
}
```

Response:

```json
{
  "error": "All feature values must be numeric"
}
```

---

# Notes

This project uses the Flask development server and is intended for educational purposes.

For production deployment:
- Gunicorn or another WSGI server should be used
- Docker containerization is recommended
- HTTPS should be enabled
- Monitoring and logging should be added