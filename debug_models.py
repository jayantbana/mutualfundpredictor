import joblib
import numpy as np
import pandas as pd
import os

# Load models
MODELS_DIR = 'models'
try:
    risk_model = joblib.load(os.path.join(MODELS_DIR, 'risk_model.pkl'))
    signal_model = joblib.load(os.path.join(MODELS_DIR, 'signal_model.pkl'))
    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
    label_encoders = joblib.load(os.path.join(MODELS_DIR, 'label_encoders.pkl'))
    print("✓ Models loaded successfully")
except Exception as e:
    print(f"✗ Error loading models: {e}")
    exit(1)

def test_prediction(return_1y, volatility, fund_type):
    print(f"\nTesting with: Return 1Y={return_1y}%, Volatility={volatility}%, Type={fund_type}")
    
    # Default other values
    return_1m = return_1y / 12
    return_3m = return_1y / 4
    return_6m = return_1y / 2
    return_3y = return_1y * 3
    expense_ratio = 1.5
    aum = 5000
    sharpe_ratio = 1.0
    
    # Encode fund_type
    fund_type_encoded = label_encoders['fund_type'].transform([fund_type])[0]
    
    # Create feature array
    features = np.array([[
        return_1m, return_3m, return_6m, return_1y, return_3y,
        expense_ratio, aum, volatility, sharpe_ratio, fund_type_encoded
    ]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Predict risk
    risk_proba = risk_model.predict_proba(features_scaled)[0]
    risk_confidence = max(risk_proba) * 100
    risk_pred = risk_model.predict(features_scaled)[0]
    risk_label = label_encoders['risk_level'].inverse_transform([risk_pred])[0]
    
    # Predict signal
    signal_proba = signal_model.predict_proba(features_scaled)[0]
    signal_confidence = max(signal_proba) * 100
    signal_pred = signal_model.predict(features_scaled)[0]
    signal_label = label_encoders['recommendation'].inverse_transform([signal_pred])[0]
    
    print(f"Risk: {risk_label} (Conf: {risk_confidence:.2f}%)")
    print(f"Signal: {signal_label} (Conf: {signal_confidence:.2f}%)")
    print(f"Probabilities (Risk): {risk_proba}")
    print(f"Probabilities (Signal): {signal_proba}")

# Test cases
test_prediction(15.0, 18.0, 'Equity')  # Should be Medium/High risk, Buy/Hold
test_prediction(5.0, 5.0, 'Debt')      # Should be Low risk, Hold
test_prediction(30.0, 25.0, 'Equity')  # Should be High risk, Buy
test_prediction(-5.0, 15.0, 'Equity')  # Should be Medium risk, Sell
