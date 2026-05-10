# Iris Model Deployment

## What the model does
This repository contains a RandomForest classifier trained on the Iris dataset. The model predicts the species of an iris flower from four numeric features: sepal length, sepal width, petal length and petal width. The API returns the predicted species name and class probabilities.

## How to run

- Install dependencies (recommended in a venv):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- Start the Flask app locally:

```bash
python app.py
```

The API will listen on port 5000 by default.

## API Specification

- `GET /health`
  - Response: 200
  - Body: { "status": "healthy" }

- `POST /predict`
  - Request JSON: { "features": [sepal_len, sepal_wid, petal_len, petal_wid] }
  - Validations: `features` key present, list length == 4, all numeric.
  - Success Response: 200
    - Body: { "predicted_class": "setosa", "probabilities": {"setosa": 0.9, "versicolor": 0.1, "virginica": 0.0} }
  - Error Response: 400 with JSON describing the validation error.

- `POST /predict_batch`
  - Request JSON: { "samples": [[f1,f2,f3,f4], [f1,f2,f3,f4], ...] }
  - Success Response: 200
    - Body: { "predictions": [ {"predicted_class": "setosa", "probabilities": {...}}, ... ] }

## Examples

- curl single prediction:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

- Python `requests` single prediction:

```python
import requests
resp = requests.post('http://localhost:5000/predict', json={"features": [5.1,3.5,1.4,0.2]})
print(resp.json())
```

- curl batch prediction:

```bash
curl -X POST http://localhost:5000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{"samples": [[5.1,3.5,1.4,0.2],[6.2,2.8,4.8,1.8]]}'
```

## Notes
- For production, run behind a WSGI server (gunicorn/uvicorn) and use environment variables for configuration.
- Consider model versioning, monitoring, and an inference server for high throughput.
