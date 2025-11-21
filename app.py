# app.py

from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load saved model and scaler
with open('loan_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Convert input to numpy array
    input_data = np.array([[data['age'], data['income'], data['credit'], data['loan']]])
    input_scaled = scaler.transform(input_data)

    # Predict class
    prediction = model.predict(input_scaled)[0]

    # Predict probability
    proba = model.predict_proba(input_scaled)[0][1]  # probability of approval
    proba_percent = round(proba * 100, 2)

    status = 'Approved' if prediction == 1 else 'Not Approved'

    return jsonify({'status': status, 'probability': proba_percent})

if __name__ == '__main__':
    app.run(debug=True)
