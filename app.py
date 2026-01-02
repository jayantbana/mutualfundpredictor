"""
Flask backend for Mutual Fund Advisor
"""
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load models
MODELS_DIR = 'models'
risk_model = None
signal_model = None
scaler = None
label_encoders = None

def load_models():
    """Load trained models"""
    global risk_model, signal_model, scaler, label_encoders
    
    # Check if models directory exists
    if not os.path.exists(MODELS_DIR):
        print(f" Models directory '{MODELS_DIR}' not found")
        return False
    
    try:
        risk_model = joblib.load(os.path.join(MODELS_DIR, 'risk_model.pkl'))
        signal_model = joblib.load(os.path.join(MODELS_DIR, 'signal_model.pkl'))
        # scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl')) # No longer used
        label_encoders = joblib.load(os.path.join(MODELS_DIR, 'label_encoders.pkl'))
        print("✓ Models loaded successfully")
        return True
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        return False

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Make predictions based on user input"""
    try:
        
        data = request.get_json()
        
        
        return_1m = float(data.get('return_1m', 0))
        return_3m = float(data.get('return_3m', 0))
        return_6m = float(data.get('return_6m', 0))
        return_1y = float(data.get('return_1y', 0))
        return_3y = float(data.get('return_3y', 0))
        expense_ratio = float(data.get('expense_ratio', 1.5))
        aum = float(data.get('aum', 1000))
        volatility = float(data.get('volatility', 15))
        sharpe_ratio = float(data.get('sharpe_ratio', 1.0))
        fund_type = data.get('fund_type', 'Equity')
        
        # Encode fund_type
        fund_type_encoded = label_encoders['fund_type'].transform([fund_type])[0]
        
        # Create feature array
        features = np.array([[
            return_1m, return_3m, return_6m, return_1y, return_3y,
            expense_ratio, aum, volatility, sharpe_ratio, fund_type_encoded
        ]])
        
       
        features_scaled = features
        
       
        risk_level_encoded = risk_model.predict(features_scaled)[0]
        risk_level = label_encoders['risk_level'].inverse_transform([risk_level_encoded])[0]
        risk_proba = risk_model.predict_proba(features_scaled)[0]
        risk_confidence = max(risk_proba) * 100
        
        
        recommendation_encoded = signal_model.predict(features_scaled)[0]
        recommendation = label_encoders['recommendation'].inverse_transform([recommendation_encoded])[0]
        signal_proba = signal_model.predict_proba(features_scaled)[0]
        signal_confidence = max(signal_proba) * 100
        
        
        overall_confidence = (risk_confidence + signal_confidence) / 2
        
        # Generate explanation
        explanation = generate_explanation(
            risk_level, recommendation, return_1y, volatility, 
            sharpe_ratio, fund_type
        )
        
        # Prepare response
        response = {
            'success': True,
            'risk_level': risk_level,
            'recommendation': recommendation,
            'confidence': round(overall_confidence, 1),
            'risk_confidence': round(risk_confidence, 1),
            'signal_confidence': round(signal_confidence, 1),
            'explanation': explanation,
            'metrics': {
                'return_1y': return_1y,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio,
                'fund_type': fund_type
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

def generate_explanation(risk_level, recommendation, return_1y, volatility, sharpe_ratio, fund_type):
    """Generate human-readable explanation"""
    explanations = []
    
    # Risk explanation
    if risk_level == "Low":
        explanations.append(f"This is a low-risk {fund_type.lower()} fund with volatility of {volatility:.1f}%.")
    elif risk_level == "Medium":
        explanations.append(f"This is a medium-risk {fund_type.lower()} fund with moderate volatility of {volatility:.1f}%.")
    else:
        explanations.append(f"This is a high-risk {fund_type.lower()} fund with high volatility of {volatility:.1f}%.")
    
    # Performance explanation
    if return_1y > 15:
        explanations.append(f"The fund has shown excellent 1-year returns of {return_1y:.1f}%.")
    elif return_1y > 10:
        explanations.append(f"The fund has shown good 1-year returns of {return_1y:.1f}%.")
    elif return_1y > 5:
        explanations.append(f"The fund has shown moderate 1-year returns of {return_1y:.1f}%.")
    else:
        explanations.append(f"The fund has shown weak 1-year returns of {return_1y:.1f}%.")
    
    # Sharpe ratio explanation
    if sharpe_ratio > 1.5:
        explanations.append(f"The Sharpe ratio of {sharpe_ratio:.2f} indicates excellent risk-adjusted returns.")
    elif sharpe_ratio > 1:
        explanations.append(f"The Sharpe ratio of {sharpe_ratio:.2f} indicates good risk-adjusted returns.")
    elif sharpe_ratio > 0.5:
        explanations.append(f"The Sharpe ratio of {sharpe_ratio:.2f} indicates moderate risk-adjusted returns.")
    else:
        explanations.append(f"The Sharpe ratio of {sharpe_ratio:.2f} indicates poor risk-adjusted returns.")
    
    # Recommendation explanation
    if recommendation == "BUY":
        explanations.append("✓ This is a good time to invest in this fund.")
    elif recommendation == "SELL":
        explanations.append("⚠ Consider exiting or avoiding this fund.")
if __name__ == '__main__':
    # Load models on startup
    if load_models():
        print("\n" + "="*50)
        print("Starting Mutual Fund Advisor Server")
        print("="*50)
        print("\nOpen http://localhost:5000 in your browser\n")
        app.run(debug=False, port=5000)
    else:
        print("\n✗ Failed to load models. Please run train_models.py first!")
        print("="*50)
        print("\nOpen http://localhost:5000 in your browser\n")
        app.run(debug=True, port=5000)
   