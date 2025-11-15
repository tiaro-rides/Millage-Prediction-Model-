from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and encoders
model = joblib.load('fuel_economy_model.pkl')
fuel_encoder = joblib.load('fuel_type_encoder.pkl')
transmission_encoder = joblib.load('transmission_encoder.pkl')

@app.route('/predict')
def predict_mileage():
    year = int(request.args.get('year'))
    fuel_type = request.args.get('fuel_type')
    transmission_type = request.args.get('transmission_type')
    engine_cc = int(request.args.get('engine_cc'))
    
    # Prepare input data with exact column names from training
    X = [[year, fuel_encoder.transform([fuel_type])[0], transmission_encoder.transform([transmission_type])[0], engine_cc]]
    
    # Make prediction
    prediction = model.predict(X)[0]
    
    return jsonify({"predicted_mileage": round(prediction, 2)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)