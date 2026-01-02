# Mutual Fund Advisor

A Flask-based web application that provides intelligent investment recommendations for mutual funds using machine learning models.

## Features

- **Risk Assessment**: ML model predicts fund risk level (Low, Medium, High)
- **Investment Signals**: Signal model provides buy/sell recommendations
- **Confidence Metrics**: Displays confidence scores for predictions
- **Detailed Explanations**: Human-readable analysis of fund metrics
- **Real-time Predictions**: Fast inference on user input

## Project Structure

```
.
├── app.py                  # Flask backend application
├── train_models.py         # Model training script
├── collect_data.py         # Data collection utilities
├── debug_models.py         # Model debugging tools
├── requirements.txt        # Python dependencies
├── data/
│   └── mutual_funds.csv    # Training data
├── models/                 # Trained model storage
│   ├── risk_model.pkl
│   ├── signal_model.pkl
│   └── label_encoders.pkl
├── static/                 # Frontend assets
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
└── templates/
    └── index.html          # Main web interface
```

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd talrn
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train models** (if not already done)
   ```bash
   python train_models.py
   ```

## Usage

1. **Start the Flask server**
   ```bash
   python app.py
   ```

2. **Open in browser**
   Navigate to `http://localhost:5000`

3. **Enter fund metrics**
   - 1-month, 3-month, 6-month, 1-year, 3-year returns
   - Expense ratio
   - Assets Under Management (AUM)
   - Volatility
   - Sharpe ratio
   - Fund type (Equity, Debt, Hybrid, etc.)

4. **Get predictions**
   - Risk level assessment
   - Buy/Sell recommendation
   - Confidence scores
   - Detailed explanation

## Input Features

| Feature | Description | Unit |
|---------|-------------|------|
| return_1m | 1-month return | % |
| return_3m | 3-month return | % |
| return_6m | 6-month return | % |
| return_1y | 1-year return | % |
| return_3y | 3-year return | % |
| expense_ratio | Annual expense ratio | % |
| aum | Assets under management | Millions |
| volatility | Fund volatility | % |
| sharpe_ratio | Risk-adjusted return measure | Decimal |
| fund_type | Type of fund | Categorical |

## Output Prediction

The application returns:
- **Risk Level**: Low, Medium, or High
- **Recommendation**: BUY or SELL
- **Confidence**: Overall prediction confidence (0-100%)
- **Explanation**: Human-readable analysis of the fund

## Requirements

See `requirements.txt` for Python dependencies including:
- Flask
- scikit-learn
- pandas
- numpy
- joblib

## API Endpoints

### GET `/`
Serves the main web interface.

### POST `/predict`
**Request body:**
```json
{
  "return_1m": 2.5,
  "return_3m": 5.0,
  "return_6m": 8.5,
  "return_1y": 15.0,
  "return_3y": 30.0,
  "expense_ratio": 1.5,
  "aum": 1000,
  "volatility": 15,
  "sharpe_ratio": 1.2,
  "fund_type": "Equity"
}
```

**Response:**
```json
{
  "success": true,
  "risk_level": "Medium",
  "recommendation": "BUY",
  "confidence": 87.5,
  "risk_confidence": 85.0,
  "signal_confidence": 90.0,
  "explanation": "...",
  "metrics": {...}
}
```

## Model Training

Run the training script to retrain models:
```bash
python train_models.py
```

This will:
1. Load data from `data/mutual_funds.csv`
2. Preprocess and scale features
3. Train risk classification model
4. Train investment signal model
5. Save models to `models/` directory

## Development

- **Debug models**: Run `debug_models.py` for model inspection
- **Collect data**: Use `collect_data.py` for data gathering
- **Frontend**: Modify `templates/index.html` and `static/` for UI changes

## Notes

- Models must be trained before first use
- The scaler preprocessing step is currently disabled
- Feature normalization is handled during model training

## License

MIT License

## Author

Jayant
