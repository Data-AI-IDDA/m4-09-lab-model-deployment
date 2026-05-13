# Iris Species Classifier API

## Overview
This API serves a machine learning model trained on the Iris dataset. It classifies iris flowers into one of three species (setosa, versicolor, or virginica) based on four physical measurements: sepal length, sepal width, petal length, and petal width.

## How to Run

1. **Install dependencies**:
   ```bash
   pip install flask joblib numpy scikit-learn
   ```

2. **Ensure model artifacts are present**:
   Make sure `model.joblib` and `target_names.joblib` are in the same directory as `app.py`.

3. **Start the server**:
   ```bash
   python app.py
   ```
   The API will be available at `http://localhost:5000`.

## API Specification

### 1. Health Check
- **Endpoint**: `/health`
- **Method**: `GET`
- **Description**: Checks if the API is running and healthy.
- **Response**: `{"status": "healthy"}` (200 OK)

### 2. Single Prediction
- **Endpoint**: `/predict`
- **Method**: `POST`
- **Request Body**:
  ```json
  {
    "features": [5.1, 3.5, 1.4, 0.2]
  }
  ```
- **Response**:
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

### 3. Batch Prediction
- **Endpoint**: `/predict_batch`
- **Method**: `POST`
- **Request Body**:
  ```json
  {
    "samples": [
      [5.1, 3.5, 1.4, 0.2],
      [6.7, 3.0, 5.2, 2.3]
    ]
  }
  ```
- **Response**:
  ```json
  {
    "predictions": [
      {
        "predicted_class": "setosa",
        "probabilities": { ... }
      },
      {
        "predicted_class": "virginica",
        "probabilities": { ... }
      }
    ]
  }
  ```

## Example Requests

### Python
```python
import requests

url = "http://localhost:5000/predict"
data = {"features": [5.1, 3.5, 1.4, 0.2]}
response = requests.post(url, json=data)
print(response.json())
```

### curl
```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```
