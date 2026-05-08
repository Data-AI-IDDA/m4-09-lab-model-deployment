Aşağıda sənin Task 4 üçün **tam hazır Markdown (.md) faylı** var. Direkt `deployment/README.md` içində istifadə edə bilərsən.

---

````md
# 🌸 Iris Model Deployment API

## 📌 What the model does

This project is a machine learning classification system that predicts the species of an Iris flower based on four input features: sepal length, sepal width, petal length, and petal width.

A RandomForestClassifier is trained on the Iris dataset and deployed using a Flask REST API. The API receives numerical flower measurements and returns the predicted species along with probability scores for each class.

This project demonstrates a full machine learning workflow including training, model serialization, API deployment, and real-world testing.

---

## ⚙️ How to run

### 1. Install dependencies

```bash
pip install flask joblib scikit-learn numpy requests
````

---

### 2. Train the model

Run the Jupyter Notebook:

```bash
m4-09-model-deployment.ipynb
```

This will generate:

* model.joblib
* target_names.joblib

---

### 3. Start the Flask API

```bash
python app.py
```

The server will run at:

```
http://localhost:5000
```

---

## 🌐 API Specification

### 🔹 Health Check

**Endpoint:**

```
GET /health
```

**Response:**

```json
{
  "status": "healthy"
}
```

---

### 🔹 Single Prediction

**Endpoint:**

```
POST /predict
```

**Request:**

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

**Response:**

```json
{
  "predicted_class": "setosa",
  "probabilities": {
    "setosa": 0.92,
    "versicolor": 0.05,
    "virginica": 0.03
  }
}
```

---

### 🔹 Batch Prediction

**Endpoint:**

```
POST /predict_batch
```

**Request:**

```json
{
  "samples": [
    [5.1, 3.5, 1.4, 0.2],
    [6.0, 3.0, 4.8, 1.8]
  ]
}
```

**Response:**

```json
[
  {
    "predicted_class": "setosa",
    "probabilities": {
      "setosa": 0.92,
      "versicolor": 0.05,
      "virginica": 0.03
    }
  },
  {
    "predicted_class": "virginica",
    "probabilities": {
      "setosa": 0.02,
      "versicolor": 0.10,
      "virginica": 0.88
    }
  }
]
```

---

## 🧪 Example Usage

### Python (requests)

```python
import requests

BASE = "http://localhost:5000"

response = requests.post(
    f"{BASE}/predict",
    json={"features": [5.1, 3.5, 1.4, 0.2]}
)

print(response.json())
```

---

### cURL

```bash
curl -X POST http://localhost:5000/predict \
-H "Content-Type: application/json" \
-d '{"features":[5.1,3.5,1.4,0.2]}'
```
