# Iris Species Classification API

## Description
This model uses a Random Forest Classifier trained on the Iris dataset to predict the species of a flower based on its sepal and petal dimensions. It serves predictions through a lightweight Flask REST API.

## How to Run
1. **Install Dependencies:**
   ```bash
   pip install flask joblib scikit-learn numpy
Start the Server:

Bash
python app.py
Access API: The server will be available at http://localhost:5000.

API Specification
1. Health Check
Endpoint: /health

Method: GET

Response: {"status": "healthy"}

2. Predict (Single)
Endpoint: /predict

Method: POST

Payload: {"features": [sepal_length, sepal_width, petal_length, petal_width]}

Success Response: ```json
{
"predicted_class": "setosa",
"probabilities": {"setosa": 1.0, "versicolor": 0.0, "virginica": 0.0}
}


3. Predict Batch
Endpoint: /predict_batch

Method: POST

Payload: {"samples": [[f1, f2, f3, f4], [f1, f2, f3, f4]]}