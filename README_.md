# Iris Species Classifier — API Documentation

## What the Model Does

This service exposes a trained `RandomForestClassifier` (100 trees, scikit-learn) that predicts the species of an Iris flower from four morphological measurements: **sepal length**, **sepal width**, **petal length**, and **petal width** (all in centimetres). The model was trained on the classic Iris dataset (120 training samples) and achieves ~97–100% accuracy on the held-out test set. It returns both the predicted species name and the full probability distribution across all three classes (setosa, versicolor, virginica).

---

## How to Run

### 1. Prerequisites

```bash
pip install flask joblib scikit-learn numpy
```

### 2. Train and serialize the model

Open and run the notebook (or execute the training cells manually):

```bash
jupyter nbconvert --to notebook --execute m4-09-model-deployment.ipynb
```

This produces `model.joblib` and `target_names.joblib` in the project root.

### 3. Start the API server

```bash
python app.py
```

Expected output:
```
 * Running on http://127.0.0.1:5000
 * Debug mode: on
```

The server listens on **port 5000** by default.

---

## API Specification

### Base URL

```
http://localhost:5000
```

---

### `GET /health`

Liveness check. Returns 200 if the service is running and the model is loaded.

**Response** `200 OK`:
```json
{
  "status": "healthy"
}
```

---

### `POST /predict`

Run inference on a single Iris sample.

**Request headers:**
```
Content-Type: application/json
```

**Request body:**
```json
{
  "features": [<sepal_length>, <sepal_width>, <petal_length>, <petal_width>]
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `features` | array of 4 numbers | Yes | Measurements in cm: sepal length, sepal width, petal length, petal width |

**Response** `200 OK`:
```json
{
  "predicted_class": "setosa",
  "probabilities": {
    "setosa":     0.97,
    "versicolor": 0.02,
    "virginica":  0.01
  }
}
```

**Error responses:**

| Status | Condition | Example body |
|--------|-----------|--------------|
| `400` | Missing `features` key | `{"error": "Missing required key 'features'. ..."}` |
| `400` | Wrong number of features | `{"error": "Expected exactly 4 features ... but received 3."}` |
| `400` | Non-numeric values | `{"error": "All feature values must be numeric. ..."}` |
| `400` | Body is not valid JSON | `{"error": "Request body must be valid JSON."}` |

---

### `POST /predict_batch`

Run inference on multiple samples in a single request.

**Request body:**
```json
{
  "samples": [
    [5.1, 3.5, 1.4, 0.2],
    [6.7, 3.0, 5.2, 2.3],
    [5.8, 2.7, 4.1, 1.0]
  ]
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `samples` | array of arrays | Yes | Each inner array must contain exactly 4 numeric values |

**Response** `200 OK`:
```json
{
  "predictions": [
    {
      "predicted_class": "setosa",
      "probabilities": {"setosa": 0.97, "versicolor": 0.02, "virginica": 0.01}
    },
    {
      "predicted_class": "virginica",
      "probabilities": {"setosa": 0.0, "versicolor": 0.04, "virginica": 0.96}
    },
    {
      "predicted_class": "versicolor",
      "probabilities": {"setosa": 0.0, "versicolor": 0.78, "virginica": 0.22}
    }
  ],
  "count": 3
}
```

**Error responses:** Same 400 codes as `/predict`, with an additional `failed_index` field indicating which sample in the array was malformed.

---

## Example Requests

### curl

**Health check:**
```bash
curl http://localhost:5000/health
```

**Single prediction:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

**Batch prediction:**
```bash
curl -X POST http://localhost:5000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{
    "samples": [
      [5.1, 3.5, 1.4, 0.2],
      [6.7, 3.0, 5.2, 2.3]
    ]
  }'
```

**Trigger a 400 error (wrong number of features):**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4]}'
```

---

### Python `requests`

```python
import requests

BASE = "http://localhost:5000"

# Health check
print(requests.get(f"{BASE}/health").json())
# → {'status': 'healthy'}

# Single prediction
r = requests.post(f"{BASE}/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
print(r.json())
# → {'predicted_class': 'setosa', 'probabilities': {...}}

# Batch prediction
samples = [[5.1, 3.5, 1.4, 0.2], [6.7, 3.0, 5.2, 2.3], [5.8, 2.7, 4.1, 1.0]]
r = requests.post(f"{BASE}/predict_batch", json={"samples": samples})
for item in r.json()["predictions"]:
    print(item["predicted_class"], item["probabilities"])
```

---

## Project Structure

```
project/
├── app.py                          # Flask REST API
├── m4-09-model-deployment.ipynb    # Training, testing, and reflection notebook
├── model.joblib                    # Serialized RandomForestClassifier
├── target_names.joblib             # Serialized class name array
└── deployment/
    └── README.md                   # This file
```

---

## Notes

- The Flask dev server (`debug=True`) is for development only. For production use, serve with **Gunicorn**: `gunicorn -w 4 app:app`.
- Model artifacts (`model.joblib`, `target_names.joblib`) must be present in the working directory when `app.py` starts. Set the `MODEL_PATH` environment variable to override the default path.
- All feature values are cast to `float64` internally — integer inputs like `5` are accepted.
