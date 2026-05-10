# Iris Species Classifier — Deployment Guide

## What the Model Does

This service wraps a Random Forest classifier (100 trees, scikit-learn) trained on
the Fisher Iris dataset. Given four measurements of an Iris flower — sepal length,
sepal width, petal length, and petal width (all in centimetres) — it predicts the
species: setosa, versicolor, or virginica. The model achieves 100% accuracy on the
held-out test set and returns both the predicted species name and a probability score
for each class, making it easy for callers to apply their own confidence thresholds.

---

## How to Run

**1. Clone the repo and enter the project folder**
```bash
git clone https://github.com/your-org/iris-classifier.git
cd iris-classifier
```

**2. Create and activate a virtual environment**
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install scikit-learn flask joblib numpy
```

**4. Train the model and save the artefacts**
```bash
python train.py
# Produces: model.joblib, target_names.joblib
```

**5. Start the API server**
```bash
python app.py
# Listening on http://localhost:5000
```

The server is ready when you see: Running on http://127.0.0.1:5000

---

## API Specification

### GET `/health`

Liveness probe — used by load balancers to confirm the service is alive.

| | |
|---|---|
| **Response** | `200 OK` |
| **Body** | `{ "status": "healthy" }` |

---

### POST `/predict`

Classify a single Iris sample.

**Request**

| Field | Type | Description |
|-------|------|-------------|
| `features` | `number[4]` | `[sepal_length, sepal_width, petal_length, petal_width]` in cm |

**Success — 200 OK**

| Field | Type | Description |
|-------|------|-------------|
| `predicted_class` | `string` | Species name |
| `probabilities` | `object` | Map of `class → probability` (sums to 1.0) |

**Errors**

| Status | Cause |
|--------|-------|
| `400` | `features` key is missing from request body |
| `400` | `features` does not contain exactly 4 values |
| `400` | One or more values in `features` are non-numeric |

---

### POST `/predict_batch`

Classify multiple samples in a single round-trip.

**Request**

| Field | Type | Description |
|-------|------|-------------|
| `samples` | `number[][4]` | List of feature arrays, each with exactly 4 values |

**Success — 200 OK**

| Field | Type | Description |
|-------|------|-------------|
| `predictions` | `array` | Ordered list of `{ predicted_class, probabilities }` objects |

---

## Example Requests & Responses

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
     -d '{
           "samples": [
             [5.1, 3.5, 1.4, 0.2],
             [6.7, 3.1, 4.7, 1.5],
             [6.3, 3.3, 6.0, 2.5]
           ]
         }'
```

### Python `requests`

```python
import requests

BASE = "http://localhost:5000"

# Health check
r = requests.get(f"{BASE}/health")
print(r.json())
# {'status': 'healthy'}

# Single prediction
r = requests.post(f"{BASE}/predict",
                  json={"features": [5.1, 3.5, 1.4, 0.2]})
print(r.json())

# Batch prediction
r = requests.post(f"{BASE}/predict_batch",
                  json={"samples": [
                      [5.1, 3.5, 1.4, 0.2],
                      [6.7, 3.1, 4.7, 1.5],
                      [6.3, 3.3, 6.0, 2.5]
                  ]})
print(r.json())
```

### Example responses

**`/predict` — success**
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

**`/predict` — 400 error (wrong feature count)**
```json
{
  "error": "Expected exactly 4 feature values, got 3"
}
```

**`/predict_batch` — success**
```json
{
  "predictions": [
    {
      "predicted_class": "setosa",
      "probabilities": { "setosa": 1.0, "versicolor": 0.0, "virginica": 0.0 }
    },
    {
      "predicted_class": "versicolor",
      "probabilities": { "setosa": 0.0, "versicolor": 0.97, "virginica": 0.03 }
    },
    {
      "predicted_class": "virginica",
      "probabilities": { "setosa": 0.0, "versicolor": 0.02, "virginica": 0.98 }
    }
  ]
}
```