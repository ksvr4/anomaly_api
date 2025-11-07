from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load models
model = joblib.load("isolation.joblib")
tfidf = joblib.load("tfidf_vectorizer.joblib")
svd = joblib.load("svd_reducer.joblib")
scaler = joblib.load("scaler.joblib")

@app.route('/')
def home():
    return jsonify({"message": "Anomaly Detection API is running on Azure!"})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    features = np.array(data['features']).reshape(1, -1)
    message = [data.get('message', '')]
    tfidf_features = tfidf.transform(message)
    svd_features = svd.transform(tfidf_features)
    combined = np.hstack([features, svd_features])
    scaled = scaler.transform(combined)
    prediction = model.predict(scaled)
    return jsonify({'prediction': int(prediction[0])})

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", 5000)))

