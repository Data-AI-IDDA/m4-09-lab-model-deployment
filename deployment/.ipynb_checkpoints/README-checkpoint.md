# 🧠 Model Overview

This project is a simple machine learning API that predicts the species of an Iris flower based on four input features: sepal length, sepal width, petal length, and petal width.

A `RandomForestClassifier` model was trained on the classic Iris dataset and then saved using `joblib`. The model is served through a Flask REST API so that it can be accessed by other applications or users in real time.

---

# 🚀 How to Run the Project

Follow these steps to run the project locally:

## 1. Install dependencies

```bash
pip install flask joblib numpy scikit-learn
2. Train and save the model

Run the Jupyter Notebook:

m4-09-model-deployment.ipynb

This will generate:

model.joblib
target_names.joblib
3. Start the API server
python app.py

Server will run at:

http://127.0.0.1:5000
🌐 API Specification
🔵 Health Check

Endpoint:

GET /health

Response:

{
  "status": "healthy"
}
🟢 Single Prediction

Endpoint:

POST /predict

Request:

{
  "features": [5.1, 3.5, 1.4, 0.2]
}

Response:

{
  "predicted_class": "setosa",
  "probabilities": {
    "setosa": 0.98,
    "versicolor": 0.01,
    "virginica": 0.01
  }
}
🔵 Batch Prediction

Endpoint:

POST /predict_batch

Request:

{
  "samples": [
    [5.1, 3.5, 1.4, 0.2],
    [6.2, 2.8, 4.8, 1.8]
  ]
}

Response:

{
  "predictions": ["setosa", "virginica"]
}