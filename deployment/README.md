# Iris Species Classifier — Deployment Documentation

## What the Model Does

This service wraps a Random Forest classifier trained on the classic Iris dataset. Given four flower measurements — sepal length, sepal width, petal length, and petal width (all in centimetres) — the model predicts which of the three Iris species the flower belongs to: *setosa*, *versicolor*, or *virginica*. The response includes both the predicted class name and the probability score for every class, so callers can judge prediction confidence.

---

## How to Run

### 1. Install dependencies

```bash
pip install flask joblib requests scikit-learn numpy pandas
```

### 2. Train the model and create the `.joblib` files

Open and run the notebook top-to-bottom:

```bash
jupyter notebook m4-09-model-deployment.ipynb
```

After running Task 1 you will have `model.joblib` and `target_names.joblib` in the project directory.

### 3. Start the Flask server

```bash
python app.py
```

The server listens on **http://localhost:5000** by default.

---

## API Specification

### `GET /health`

Confirms the service is running.

| Field | Value |
|---|---|
| Method | GET |
| URL | `/health` |
| Auth | None |

**Response 200**

```json
{ "status": "healthy" }
```

---

### `POST /predict`

Returns a species prediction for a single flower sample.

| Field | Value |
|---|---|
| Method | POST |
| URL | `/predict` |
| Content-Type | `application/json` |

**Request body**

```json
{
  "features": [sepal_length, sepal_width, petal_length, petal_width]
}
```

| Field | Type | Description |
|---|---|---|
| `features` | list[float] | Exactly 4 numeric measurements in cm |

**Response 200**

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

**Response 400** — validation error

```json
{ "error": "descriptive error message" }
```

---

### `POST /predict_batch`

Returns predictions for multiple flower samples in one call.

| Field | Value |
|---|---|
| Method | POST |
| URL | `/predict_batch` |
| Content-Type | `application/json` |

**Request body**

```json
{
  "samples": [
    [5.1, 3.5, 1.4, 0.2],
    [6.7, 3.0, 5.2, 2.3]
  ]
}
```

**Response 200**

```json
{
  "predictions": [
    {
      "predicted_class": "setosa",
      "probabilities": { "setosa": 1.0, "versicolor": 0.0, "virginica": 0.0 }
    },
    {
      "predicted_class": "virginica",
      "probabilities": { "setosa": 0.0, "versicolor": 0.04, "virginica": 0.96 }
    }
  ]
}
```

---

## Example Requests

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
  -d '{"samples": [[5.1, 3.5, 1.4, 0.2], [6.7, 3.0, 5.2, 2.3]]}'
```

### Python `requests`

```python
import requests

BASE = "http://localhost:5000"

# Health check
r = requests.get(f"{BASE}/health")
print(r.json())  # {'status': 'healthy'}

# Single prediction
r = requests.post(f"{BASE}/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
print(r.json())
# {'predicted_class': 'setosa', 'probabilities': {'setosa': 1.0, ...}}

# Batch prediction
samples = [[5.1, 3.5, 1.4, 0.2], [6.7, 3.0, 5.2, 2.3]]
r = requests.post(f"{BASE}/predict_batch", json={"samples": samples})
print(r.json())
```
