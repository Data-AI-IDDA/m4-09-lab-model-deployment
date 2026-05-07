# Iris Classification Flask API Project

# Task 1 — Train & Serialize the Model

## Model Training

The Iris dataset was loaded from scikit-learn and split into training and testing sets using an 80/20 split with `random_state=42`.

A `RandomForestClassifier` with:

```python
RandomForestClassifier(n_estimators=100, random_state=42)
```

was trained on the training data.

---

## Model Evaluation

### Accuracy

```text
Accuracy: 0.9000
```

### Classification Report

```text
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       0.82      0.90      0.86        10
   virginica       0.89      0.80      0.84        10

    accuracy                           0.90        30
   macro avg       0.90      0.90      0.90        30
weighted avg       0.90      0.90      0.90        30
```

The model achieved 90% accuracy on the test set.

---

## Model Serialization

The trained model was saved using:

```python
joblib.dump(model, "model.joblib")
```

The target names were also saved:

```python
joblib.dump(target_names, "target_names.joblib")
```

The saved model and target names were loaded back successfully using `joblib.load()`.

### Verification Result

```text
Predictions identical: True
Loaded target names: ['setosa' 'versicolor' 'virginica']
```

This confirms that the serialized model produces identical predictions after loading.

---

# Task 2 — Flask API

## Overview

A Flask API was created with the following endpoints:

- `GET /health`
- `POST /predict`
- `POST /predict_batch`

The API validates incoming requests and returns descriptive error messages for invalid input.

---

# Task 3 — API Testing

## Health Check Test

### Request

```http
GET /health
```

### Response

```text
Status Code: 200
```

```json
{
    "status": "healthy"
}
```

The health endpoint successfully confirmed that the API service was running.

---

## Single Prediction Test

A valid Iris sample was sent to the `/predict` endpoint.

### Request

```json
{
    "features": [5.1, 3.5, 1.4, 0.2]
}
```

### Response

```text
Status Code: 200
```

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

The API successfully predicted the Iris flower species and returned class probabilities.

---

## Error Handling Tests

The API was tested with malformed requests to verify input validation.

---

### 1. Missing `features` Key

#### Response

```text
Status Code: 400
```

```json
{
    "error": "Missing 'features' key"
}
```

---

### 2. Wrong Number of Features

#### Request

```json
{
    "features": [5.1, 3.5, 1.4]
}
```

#### Response

```text
Status Code: 400
```

```json
{
    "error": "'features' must contain exactly 4 values"
}
```

---

### 3. Non-Numeric Values

#### Request

```json
{
    "features": ["a", "b", "c", "d"]
}
```

#### Response

```text
Status Code: 400
```

```json
{
    "error": "All feature values must be numeric"
}
```

These tests confirm that the API correctly validates input data and returns appropriate error messages.

---

## Batch Prediction Test

Five samples from the Iris test set were sent to the `/predict_batch` endpoint.

### Response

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
                "versicolor": 0.14,
                "virginica": 0.86
            }
        },
        {
            "predicted_class": "versicolor",
            "probabilities": {
                "setosa": 0.0,
                "versicolor": 0.81,
                "virginica": 0.19
            }
        },
        {
            "predicted_class": "versicolor",
            "probabilities": {
                "setosa": 0.0,
                "versicolor": 0.93,
                "virginica": 0.07
            }
        },
        {
            "predicted_class": "setosa",
            "probabilities": {
                "setosa": 1.0,
                "versicolor": 0.0,
                "virginica": 0.0
            }
        }
    ]
}
```

---

## Prediction Verification

The API predictions were compared against predictions generated locally using the saved model.

### Local Predictions

```python
['setosa', 'virginica', 'versicolor', 'versicolor', 'setosa']
```

### API Predictions

```python
['setosa', 'virginica', 'versicolor', 'versicolor', 'setosa']
```

### Verification Result

```text
Predictions Match:
True
```

This confirms that the Flask API returns predictions consistent with the locally loaded machine learning model.

---

# Task 4 — Reflection

## What the Model Does

This project implements a machine learning API for Iris flower classification using a Random Forest classifier trained on the Iris dataset from scikit-learn. The model predicts the species of an Iris flower based on four numeric input features: sepal length, sepal width, petal length, and petal width. The API provides endpoints for health monitoring, single predictions, and batch predictions. It also validates incoming requests and returns descriptive error messages for invalid input data.

---

# How to Run the Project

## Step 1 — Install Dependencies

```bash
pip install flask scikit-learn joblib numpy pandas requests
```

---

## Step 2 — Train and Save the Model

Run the notebook cells that train the model and generate:

- `model.joblib`
- `target_names.joblib`

---

## Step 3 — Start the Flask API

```bash
python app.py
```

The API will start at:

```text
http://localhost:5000
```

---

## Step 4 — Test the API

Run the notebook test cells or send requests using curl or Python requests.

---

# API Specification

## GET /health

Returns the health status of the API.

### Response

```json
{
    "status": "healthy"
}
```

---

## POST /predict

Predicts a single Iris flower class.

### Request Format

```json
{
    "features": [5.1, 3.5, 1.4, 0.2]
}
```

### Response Format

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

## POST /predict_batch

Predicts classes for multiple Iris flower samples.

### Request Format

```json
{
    "samples": [
        [5.1, 3.5, 1.4, 0.2],
        [6.2, 2.9, 4.3, 1.3]
    ]
}
```

### Response Format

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
        }
    ]
}
```