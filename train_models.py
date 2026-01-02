"""
Train ML models for risk classification and buy/sell recommendations
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os

class MutualFundModelTrainer:
    def __init__(self, data_path='data/mutual_funds.csv'):
        self.data_path = data_path
        self.models_dir = 'models'
        os.makedirs(self.models_dir, exist_ok=True)
        
        self.risk_model = None
        self.signal_model = None
        self.scaler = None
        self.label_encoders = {}
    
    def load_data(self):
        """Load the dataset"""
        print("Loading dataset...")
        df = pd.read_csv(self.data_path)
        print(f"Loaded {len(df)} records")
        return df
    
    def prepare_features(self, df):
        """Prepare features for training"""
        print("\nPreparing features...")
        
        # Encode fund type
        le_fund_type = LabelEncoder()
        df['fund_type_encoded'] = le_fund_type.fit_transform(df['fund_type'])
        self.label_encoders['fund_type'] = le_fund_type
        
        # Feature columns for models
        feature_cols = [
            'return_1m', 'return_3m', 'return_6m', 'return_1y', 'return_3y',
            'expense_ratio', 'aum', 'volatility', 'sharpe_ratio', 'fund_type_encoded'
        ]
        
        # Replace infinite values with NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Remove rows with missing values in features
        df_clean = df.dropna(subset=feature_cols)
        print(f"After removing missing values: {len(df_clean)} records")
        
        # Cap extreme outliers
        for col in feature_cols:
            if col != 'fund_type_encoded':
                q1 = df_clean[col].quantile(0.01)
                q99 = df_clean[col].quantile(0.99)
                df_clean[col] = df_clean[col].clip(q1, q99)
        
        return df_clean, feature_cols
    
    def train_risk_model(self, X_train, X_test, y_train, y_test):
        """Train risk classification model"""
        print("\n" + "="*50)
        print("Training Risk Classification Model")
        print("="*50)
        
        # Try RandomForest
        print("\n1. Training RandomForest...")
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_accuracy = accuracy_score(y_test, rf_pred)
        print(f"RandomForest Accuracy: {rf_accuracy:.4f}")
        
        # Try XGBoost
        print("\n2. Training XGBoost...")
        xgb_model = XGBClassifier(n_estimators=100, random_state=42, max_depth=6, eval_metric='mlogloss')
        xgb_model.fit(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        xgb_accuracy = accuracy_score(y_test, xgb_pred)
        print(f"XGBoost Accuracy: {xgb_accuracy:.4f}")
        
        # Select best model
        if xgb_accuracy > rf_accuracy:
            print(f"\n Selected XGBoost (Accuracy: {xgb_accuracy:.4f})")
            best_model = xgb_model
            best_pred = xgb_pred
        else:
            print(f"\n Selected RandomForest (Accuracy: {rf_accuracy:.4f})")
            best_model = rf_model
            best_pred = rf_pred
        
        # Print detailed metrics
        print("\nClassification Report:")
        print(classification_report(y_test, best_pred))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, best_pred))
        
        return best_model
    
    def train_signal_model(self, X_train, X_test, y_train, y_test):
        """Train buy/hold/sell recommendation model"""
        print("\n" + "="*50)
        print("Training Recommendation Model")
        print("="*50)
        
        # Try RandomForest
        print("\n1. Training RandomForest...")
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_accuracy = accuracy_score(y_test, rf_pred)
        print(f"RandomForest Accuracy: {rf_accuracy:.4f}")
        
        # Try XGBoost
        print("\n2. Training XGBoost...")
        xgb_model = XGBClassifier(n_estimators=100, random_state=42, max_depth=6, eval_metric='mlogloss')
        xgb_model.fit(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        xgb_accuracy = accuracy_score(y_test, xgb_pred)
        print(f"XGBoost Accuracy: {xgb_accuracy:.4f}")
        
        # Select best model
        if xgb_accuracy > rf_accuracy:
            print(f"\n Selected XGBoost (Accuracy: {xgb_accuracy:.4f})")
            best_model = xgb_model
            best_pred = xgb_pred
        else:
            print(f"\n Selected RandomForest (Accuracy: {rf_accuracy:.4f})")
            best_model = rf_model
            best_pred = rf_pred
        
        # Print detailed metrics
        print("\nClassification Report:")
        print(classification_report(y_test, best_pred))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, best_pred))
        
        return best_model
    
    def train(self):
        """Main training pipeline"""
        # Load data
        df = self.load_data()
        
        # Prepare features
        df_clean, feature_cols = self.prepare_features(df)
        
        # Data Augmentation: Generate synthetic samples with noise
        print("\nAugmenting data...")
        augmented_dfs = [df_clean]
        
        # Generate 5x more data with noise
        for _ in range(5):
            noise_df = df_clean.copy()
            # Add Gaussian noise to numerical features
            for col in feature_cols:
                if col != 'fund_type_encoded':
                    std = noise_df[col].std()
                    noise = np.random.normal(0, std * 0.1, size=len(noise_df))
                    noise_df[col] += noise
            augmented_dfs.append(noise_df)
            
        df_augmented = pd.concat(augmented_dfs, ignore_index=True)
        print(f"Training on {len(df_augmented)} samples (Original: {len(df_clean)})")
        
        X = df_augmented[feature_cols]
        
        # Train Risk Model
        y_risk = df_augmented['risk_level']
        
        # Encode risk labels
        le_risk = LabelEncoder()
        y_risk_encoded = le_risk.fit_transform(y_risk)
        self.label_encoders['risk_level'] = le_risk
        
        X_train_risk, X_test_risk, y_train_risk, y_test_risk = train_test_split(
            X, y_risk_encoded, test_size=0.2, random_state=42, stratify=y_risk_encoded
        )
        
        # Reduced complexity to prevent overfitting
        self.risk_model = XGBClassifier(
            n_estimators=50, 
            max_depth=3, 
            learning_rate=0.1,
            eval_metric='mlogloss',
            random_state=42
        )
        self.risk_model.fit(X_train_risk, y_train_risk)
        print(f"Risk Model Accuracy: {self.risk_model.score(X_test_risk, y_test_risk):.4f}")
        
        # Train Signal Model
        y_signal = df_augmented['recommendation']
        
        # Encode signal labels
        le_signal = LabelEncoder()
        y_signal_encoded = le_signal.fit_transform(y_signal)
        self.label_encoders['recommendation'] = le_signal
        
        X_train_signal, X_test_signal, y_train_signal, y_test_signal = train_test_split(
            X, y_signal_encoded, test_size=0.2, random_state=42, stratify=y_signal_encoded
        )
        
        # Reduced complexity
        self.signal_model = XGBClassifier(
            n_estimators=50, 
            max_depth=3, 
            learning_rate=0.1,
            eval_metric='mlogloss',
            random_state=42
        )
        self.signal_model.fit(X_train_signal, y_train_signal)
        print(f"Signal Model Accuracy: {self.signal_model.score(X_test_signal, y_test_signal):.4f}")
        
        # Save models (no scaler needed anymore)
        self.save_models()
    
    def save_models(self):
        """Save trained models"""
        print("\n" + "="*50)
        print("Saving Models")
        print("="*50)
        
        # Save risk model
        risk_model_path = os.path.join(self.models_dir, 'risk_model.pkl')
        joblib.dump(self.risk_model, risk_model_path)
        print(f"✓ Risk model saved to {risk_model_path}")
        
        # Save signal model
        signal_model_path = os.path.join(self.models_dir, 'signal_model.pkl')
        joblib.dump(self.signal_model, signal_model_path)
        print(f"✓ Signal model saved to {signal_model_path}")
        
        # Save label encoders
        encoders_path = os.path.join(self.models_dir, 'label_encoders.pkl')
        joblib.dump(self.label_encoders, encoders_path)
        print(f"✓ Label encoders saved to {encoders_path}")

if __name__ == "__main__":
    trainer = MutualFundModelTrainer()
    trainer.train()
    print("\n" + "="*50)
    print("✓ Training completed successfully!")
    print("="*50)
