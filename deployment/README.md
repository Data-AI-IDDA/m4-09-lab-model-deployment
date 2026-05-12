# Iris Species Classifier — Deployment Documentation

## What the Model Does

This project trains a Random Forest classifier on the classic Iris dataset to predict the species of an iris flower based on four measurements: sepal length, sepal width, petal length, and petal width (all in centimeters). The model is serialized with `joblib` and served through a Flask REST API that exposes endpoints for single predictions, batch predictions, and health checks. Any application that can send an HTTP request can use this service to get a predicted flower species along with per-class probabilities.

---

## How to Run

### 1. Install dependencies

```bash
pip install flask joblib requests scikit-learn numpy pandas
```

### 2. Train the model and generate the serialized files

Open and run `m4-09-model-deployment.ipynb` from top to bottom (Kernel → Restart & Run All).  
This produces two files in the project root:

- `model.joblib` — the trained Random Forest model  
- `target_names.joblib` — the three Iris class labels

### 3. Start the Flask server

```bash
python app.py
```

The server starts on `http://localhost:5000`. You should see:

```
 * Running on http://127.0.0.1:5000
 * Debug mode: on
```

### 4. Test the API

Keep the server running and execute the test cells in the notebook (Task 3), or use the `curl` / Python examples below.

---

## API Specification

### `GET /health`

Returns the service status. Used by load balancers and monitoring tools.

**Response — 200 OK**

```json
{
  "status": "healthy"
}
```

---

### `POST /predict`

Predicts the Iris species for a single flower sample.

**Request body**

| Field      | Type             | Required | Description                                          |
|------------|------------------|----------|------------------------------------------------------|
| `features` | array of 4 floats | Yes      | `[sepal_length, sepal_width, petal_length, petal_width]` |

**Response — 200 OK**

| Field              | Type    | Description                                        |
|--------------------|---------|----------------------------------------------------|
| `predicted_class`  | string  | Predicted species name (`setosa`, `versicolor`, or `virginica`) |
| `prediction_index` | integer | Numeric class index (0, 1, or 2)                   |
| `probabilities`    | object  | Mapping of each class name to its probability (0–1, rounded to 4 decimal places) |

**Error responses**

| Status | Condition                              |
|--------|----------------------------------------|
| 400    | `features` key is missing              |
| 400    | `features` does not contain exactly 4 values |
| 400    | One or more values are not numeric     |

---

### `POST /predict_batch`

Predicts Iris species for multiple samples in a single request.

**Request body**

| Field     | Type                        | Required | Description                    |
|-----------|-----------------------------|----------|--------------------------------|
| `samples` | array of arrays (each 4 floats) | Yes  | List of feature arrays         |

**Response — 200 OK**

```json
{
  "predictions": [
    {
      "predicted_class": "setosa",
      "probabilities": { "setosa": 1.0, "versicolor": 0.0, "virginica": 0.0 }
    }
  ]
}
```

---

## Example Requests and Responses

### Health check

**curl**

```bash
curl http://localhost:5000/health
```

**Python**

```python
import requests
response = requests.get("http://localhost:5000/health")
print(response.json())
# {'status': 'healthy'}
```

---

### Single prediction

**curl**

```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

**Python**

```python
import requests
response = requests.post(
    "http://localhost:5000/predict",
    json={"features": [5.1, 3.5, 1.4, 0.2]}
)
print(response.json())
```

**Response**

```json
{
  "predicted_class": "setosa",
  "prediction_index": 0,
  "probabilities": {
    "setosa": 1.0,
    "versicolor": 0.0,
    "virginica": 0.0
  }
}
```

---

### Batch prediction

**curl**

```bash
curl -X POST http://localhost:5000/predict_batch \
     -H "Content-Type: application/json" \
     -d '{
           "samples": [
             [5.1, 3.5, 1.4, 0.2],
             [6.7, 3.0, 5.2, 2.3],
             [5.9, 3.0, 5.1, 1.8],
             [4.7, 3.2, 1.3, 0.2],
             [7.0, 3.2, 4.7, 1.4]
           ]
         }'
```

**Python**

```python
import requests
response = requests.post(
    "http://localhost:5000/predict_batch",
    json={
        "samples": [
            [5.1, 3.5, 1.4, 0.2],
            [6.7, 3.0, 5.2, 2.3],
            [5.9, 3.0, 5.1, 1.8],
            [4.7, 3.2, 1.3, 0.2],
            [7.0, 3.2, 4.7, 1.4]
        ]
    }
)
print(response.json())
```

**Response**

```json
{
  "predictions": [
    {"predicted_class": "setosa",     "probabilities": {"setosa": 1.0,  "versicolor": 0.0,  "virginica": 0.0}},
    {"predicted_class": "virginica",  "probabilities": {"setosa": 0.0,  "versicolor": 0.06, "virginica": 0.94}},
    {"predicted_class": "virginica",  "probabilities": {"setosa": 0.0,  "versicolor": 0.08, "virginica": 0.92}},
    {"predicted_class": "setosa",     "probabilities": {"setosa": 1.0,  "versicolor": 0.0,  "virginica": 0.0}},
    {"predicted_class": "versicolor", "probabilities": {"setosa": 0.0,  "versicolor": 0.88, "virginica": 0.12}}
  ]
}
```

---

### Error responses

**Missing `features` field — 400**

```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"wrong_key": [5.1, 3.5, 1.4, 0.2]}'
# {"error": "Missing 'features' field in request body"}
```

**Wrong number of features — 400**

```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"features": [5.1, 3.5, 1.4]}'
# {"error": "Expected 4 features, got 3"}
```

**Non-numeric values — 400**

```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"features": ["a", "b", "c", "d"]}'
# {"error": "Feature at index 0 is not a number: a"}
```

---

## Project Structure

```
project-root/
├── m4-09-model-deployment.ipynb   # Tasks 1, 3, 4 — training, testing, reflection
├── app.py                         # Task 2 — Flask REST API
├── model.joblib                   # Serialized Random Forest model
├── target_names.joblib            # Iris class label array
└── deployment/
    └── README.md                  # This file
```
