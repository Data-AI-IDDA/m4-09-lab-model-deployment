# Iris Classification API

## Overview

This project is a Flask API that predicts Iris flower species using a machine learning model trained on the Iris dataset.

The model uses four flower measurements:
- Sepal length
- Sepal width
- Petal length
- Petal width

The classifier predicts one of three species:
- Setosa
- Versicolor
- Virginica

---

# Installation

Install the required libraries:

```bash
pip install flask joblib requests scikit-learn numpy pandas
```

---

# Running the Application

Start the Flask server with:

```bash
python app.py
```

The API will run on:

```bash
http://localhost:5000
```

---

# API Endpoints

## 1. Health Check

### Endpoint
`GET /health`

### Example Request

```bash
curl http://localhost:5000/health
```

### Example Response

```json
{
  "status": "healthy"
}
```

---

## 2. Single Prediction

### Endpoint
`POST /predict`

### Request Body

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

### Example Request

```bash
curl -X POST http://localhost:5000/predict \
-H "Content-Type: application/json" \
-d "{\"features\": [5.1, 3.5, 1.4, 0.2]}"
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
`POST /predict_batch`

### Request Body

```json
{
  "samples": [
    [5.1, 3.5, 1.4, 0.2],
    [6.0, 2.9, 4.5, 1.5]
  ]
}
```

### Example Response

```json
{
  "predictions": [
    {
      "predicted_class": "setosa"
    },
    {
      "predicted_class": "versicolor"
    }
  ]
}
```

---

# Error Handling

The API returns a 400 error for invalid requests such as:
- Missing features key
- Wrong number of features
- Non-numeric values

Example:

```json
{
  "error": "Features must contain exactly 4 values"
}
```

---

# Files

- `app.py` → Flask API
- `model.joblib` → Trained machine learning model
- `target_names.joblib` → Iris species labels
- `m4-09-model-deployment.ipynb` → Training and testing notebook