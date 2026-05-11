# Iris Model Deployment API

## What the Model Does

This project deploys a machine learning model trained on the Iris dataset. The model predicts the species of an Iris flower based on four numeric input features: sepal length, sepal width, petal length, and petal width.

The possible predicted classes are:

- `setosa`
- `versicolor`
- `virginica`

The trained model is a `RandomForestClassifier` from scikit-learn. It was trained in a Jupyter Notebook, saved using `joblib`, and then loaded inside a Flask application to serve predictions through REST API endpoints.

## How to Run

### 1. Install Required Packages

Install the required Python packages:

```bash
pip install flask joblib requests scikit-learn numpy pandas
```

If the normal `python` command does not use the correct Anaconda environment on Windows, run the application with the Anaconda Python executable:

```bash
C:\Users\User\anaconda3\python.exe app.py
```

### 2. Check Required Files

The main project folder should contain these files:

```text
app.py
model.joblib
target_names.joblib
m4-09-model-deployment.ipynb
```

The `model.joblib` file contains the trained machine learning model.

The `target_names.joblib` file contains the readable Iris class names used by the API response.

### 3. Start the Flask Server

Open Command Prompt in the project folder and run:

```bash
C:\Users\User\anaconda3\python.exe app.py
```

If the server starts successfully, the terminal should show something similar to this:

```text
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://127.0.0.1:5000
Press CTRL+C to quit
```

The terminal window should remain open while testing the API.

To stop the server, press:

```text
CTRL + C
```

## API Specification

The Flask API provides three endpoints:

- `/health`
- `/predict`
- `/predict_batch`

### 1. Health Check Endpoint

**Method:** `GET`

**Endpoint:** `/health`

**Description:**

This endpoint checks whether the Flask API server is running correctly.

**Request body:**

No request body is required.

**Example request using Python:**

```python
import requests

response = requests.get("http://127.0.0.1:5000/health")

print(response.status_code)
print(response.json())
```

**Example response:**

```json
{
  "status": "healthy"
}
```

**Expected status code:**

```text
200
```

---

### 2. Single Prediction Endpoint

**Method:** `POST`

**Endpoint:** `/predict`

**Description:**

This endpoint accepts one Iris flower sample and returns the predicted class and probability values for each class.

**Request body:**

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

The `features` list must contain exactly four numeric values in this order:

1. sepal length
2. sepal width
3. petal length
4. petal width

**Example request using Python:**

```python
import requests

response = requests.post(
    "http://127.0.0.1:5000/predict",
    json={"features": [5.1, 3.5, 1.4, 0.2]}
)

print(response.status_code)
print(response.json())
```

**Example successful response:**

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

**Expected successful status code:**

```text
200
```

**Example error response for missing `features` key:**

```json
{
  "error": "Missing 'features' key in request body."
}
```

**Example error response for wrong number of features:**

```json
{
  "error": "'features' must contain exactly 4 values."
}
```

**Example error response for non-numeric values:**

```json
{
  "error": "All feature values must be numeric."
}
```

**Expected error status code:**

```text
400
```

---

### 3. Batch Prediction Endpoint

**Method:** `POST`

**Endpoint:** `/predict_batch`

**Description:**

This endpoint accepts multiple Iris flower samples and returns predictions for all samples in one response.

**Request body:**

```json
{
  "samples": [
    [6.1, 2.8, 4.7, 1.2],
    [5.1, 3.5, 1.4, 0.2],
    [6.3, 3.3, 6.0, 2.5]
  ]
}
```

Each sample inside `samples` must contain exactly four numeric values.

**Example request using Python:**

```python
import requests

response = requests.post(
    "http://127.0.0.1:5000/predict_batch",
    json={
        "samples": [
            [6.1, 2.8, 4.7, 1.2],
            [5.1, 3.5, 1.4, 0.2],
            [6.3, 3.3, 6.0, 2.5]
        ]
    }
)

print(response.status_code)
print(response.json())
```

**Example successful response:**

```json
{
  "predictions": [
    {
      "predicted_class": "versicolor",
      "probabilities": {
        "setosa": 0.0,
        "versicolor": 0.99,
        "virginica": 0.01
      }
    },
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
        "versicolor": 0.03,
        "virginica": 0.97
      }
    }
  ]
}
```

**Expected successful status code:**

```text
200
```

**Example error response for missing `samples` key:**

```json
{
  "error": "Missing 'samples' key in request body."
}
```

**Example error response for invalid sample length:**

```json
{
  "error": "Sample at index 0 must contain exactly 4 values."
}
```

**Example error response for non-numeric values:**

```json
{
  "error": "All values in sample at index 0 must be numeric."
}
```

**Expected error status code:**

```text
400
```

## Example Requests and Responses

### Health Check Example

```python
import requests

response = requests.get("http://127.0.0.1:5000/health")

print(response.status_code)
print(response.json())
```

Example output:

```text
200
{'status': 'healthy'}
```

### Single Prediction Example

```python
import requests

response = requests.post(
    "http://127.0.0.1:5000/predict",
    json={"features": [5.1, 3.5, 1.4, 0.2]}
)

print(response.status_code)
print(response.json())
```

Example output:

```text
200
{'predicted_class': 'setosa', 'probabilities': {'setosa': 1.0, 'versicolor': 0.0, 'virginica': 0.0}}
```

### Error Handling Example

```python
import requests

response = requests.post(
    "http://127.0.0.1:5000/predict",
    json={"features": ["a", "b", "c", "d"]}
)

print(response.status_code)
print(response.json())
```

Example output:

```text
400
{'error': 'All feature values must be numeric.'}
```

### Batch Prediction Example

```python
import requests

response = requests.post(
    "http://127.0.0.1:5000/predict_batch",
    json={
        "samples": [
            [6.1, 2.8, 4.7, 1.2],
            [5.1, 3.5, 1.4, 0.2],
            [6.3, 3.3, 6.0, 2.5]
        ]
    }
)

print(response.status_code)
print(response.json())
```

Example output:

```text
200
{
  'predictions': [
    {
      'predicted_class': 'versicolor',
      'probabilities': {'setosa': 0.0, 'versicolor': 0.99, 'virginica': 0.01}
    },
    {
      'predicted_class': 'setosa',
      'probabilities': {'setosa': 1.0, 'versicolor': 0.0, 'virginica': 0.0}
    },
    {
      'predicted_class': 'virginica',
      'probabilities': {'setosa': 0.0, 'versicolor': 0.03, 'virginica': 0.97}
    }
  ]
}
```

## Notes

This lab uses Flask's built-in development server. This is acceptable for local testing and learning, but it should not be used as a production deployment server.

For production deployment, the application would need additional improvements such as a production WSGI server, containerization, environment variables, HTTPS, logging, monitoring, and model versioning.