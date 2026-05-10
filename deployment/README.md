This is a RESTful API built with Flask that serves a Random Forest model trained on the Scikit-learn Iris dataset. It provides real-time classification of iris flowers based on sepal and petal measurements.How to RunInstall dependencies: pip install flask joblib scikit-learn numpyEnsure model files exist: Place model.joblib and target_names.joblib in the root directory.Start the server: python app.pyAccess the API: The server runs on http://localhost:5000.API SpecificationEndpointMethodDescription/healthGETCheck API availability./predictPOSTPredict species for a single sample./predict_batchPOSTPredict species for multiple samples.

Example Request :


(/predict)Bashcurl -X POST http://localhost:5000/predict \
-H "Content-Type: application/json" \
-d '{"features": [5.1, 3.5, 1.4, 0.2]}'