"""
Collect mutual fund data from MFApi.in and prepare training dataset
"""
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import os

class MFDataCollector:
    def __init__(self):
        self.base_url = "https://api.mfapi.in"
        self.data_dir = "data"
        os.makedirs(self.data_dir, exist_ok=True)
    
    def get_all_funds(self):
        """Get list of all mutual funds"""
        print("Fetching list of all mutual funds...")
        response = requests.get(f"{self.base_url}/mf")
        if response.status_code == 200:
            funds = response.json()
            print(f"Found {len(funds)} mutual funds")
            return funds
        else:
            print(f"Error fetching funds: {response.status_code}")
            return []
    
    def get_fund_details(self, scheme_code):
        """Get detailed data for a specific fund"""
        try:
            response = requests.get(f"{self.base_url}/mf/{scheme_code}")
            if response.status_code == 200:
                return response.json()
            return None
        except Exception as e:
            print(f"Error fetching fund {scheme_code}: {e}")
            return None
    
    def calculate_returns(self, nav_data):
        """Calculate returns for different periods"""
        if not nav_data or len(nav_data) < 2:
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame(nav_data)
        df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
        df['nav'] = pd.to_numeric(df['nav'])
        df = df.sort_values('date')
        
        current_nav = df.iloc[-1]['nav']
        current_date = df.iloc[-1]['date']
        
        returns = {}
        
        # Calculate returns for different periods
        periods = {
            'return_1m': 30,
            'return_3m': 90,
            'return_6m': 180,
            'return_1y': 365,
            'return_3y': 1095
        }
        
        for period_name, days in periods.items():
            target_date = current_date - timedelta(days=days)
            # Find closest date
            past_data = df[df['date'] <= target_date]
            if len(past_data) > 0:
                past_nav = past_data.iloc[-1]['nav']
                returns[period_name] = ((current_nav - past_nav) / past_nav) * 100
            else:
                returns[period_name] = None
        
        # Calculate volatility (using last 252 days)
        recent_data = df.tail(252)
        if len(recent_data) > 30:
            recent_data['daily_return'] = recent_data['nav'].pct_change()
            returns['volatility'] = recent_data['daily_return'].std() * np.sqrt(252) * 100
        else:
            returns['volatility'] = None
        
        # Calculate Sharpe Ratio (assuming risk-free rate of 6%)
        if returns['return_1y'] is not None and returns['volatility'] is not None and returns['volatility'] > 0:
            risk_free_rate = 6.0
            sharpe = (returns['return_1y'] - risk_free_rate) / returns['volatility']
            # Cap extreme values
            returns['sharpe_ratio'] = max(min(sharpe, 10), -10)
        else:
            returns['sharpe_ratio'] = None
        
        returns['current_nav'] = current_nav
        
        return returns
    
    def classify_risk(self, volatility, fund_type):
        """Classify risk level based on volatility and fund type"""
        if volatility is None:
            return "Medium"
        
        # Risk thresholds based on fund type
        if "Debt" in fund_type or "Liquid" in fund_type:
            if volatility < 3:
                return "Low"
            elif volatility < 7:
                return "Medium"
            else:
                return "High"
        elif "Hybrid" in fund_type or "Balanced" in fund_type:
            if volatility < 8:
                return "Low"
            elif volatility < 15:
                return "Medium"
            else:
                return "High"
        else:  # Equity funds
            if volatility < 12:
                return "Low"
            elif volatility < 20:
                return "Medium"
            else:
                return "High"
    
    def generate_recommendation(self, returns_dict, risk_level):
        """Generate BUY/HOLD/SELL recommendation"""
        return_1y = returns_dict.get('return_1y')
        return_3m = returns_dict.get('return_3m')
        sharpe = returns_dict.get('sharpe_ratio')
        
        if return_1y is None or return_3m is None:
            return "HOLD"
        
        # BUY signals: Good returns + reasonable risk
        if return_1y > 10 and return_3m > 2 and sharpe and sharpe > 0.7:
            return "BUY"
        
        # SELL signals: Poor returns or very high risk
        if return_1y < 5 or (return_3m < 0 and risk_level == "High"):
            return "SELL"
        
        # Default to HOLD
        return "HOLD"
    
    def determine_fund_type(self, scheme_name):
        """Determine fund type from scheme name"""
        name_lower = scheme_name.lower()
        
        if any(word in name_lower for word in ['debt', 'bond', 'liquid', 'gilt', 'income']):
            return "Debt"
        elif any(word in name_lower for word in ['hybrid', 'balanced', 'aggressive hybrid']):
            return "Hybrid"
        else:
            return "Equity"
    
    def collect_dataset(self, num_funds=200):
        """Collect data for multiple funds and create dataset"""
        all_funds = self.get_all_funds()
        
        if not all_funds:
            print("No funds found!")
            return None
        
        # Sample funds to avoid too many API calls
        sampled_funds = all_funds[:num_funds]
        
        dataset = []
        
        for i, fund in enumerate(sampled_funds):
            print(f"Processing {i+1}/{len(sampled_funds)}: {fund['schemeName']}")
            
            scheme_code = fund['schemeCode']
            details = self.get_fund_details(scheme_code)
            
            if not details or 'data' not in details:
                continue
            
            nav_data = details['data']
            returns = self.calculate_returns(nav_data)
            
            if not returns or returns['return_1y'] is None:
                continue
            
            fund_type = self.determine_fund_type(fund['schemeName'])
            risk_level = self.classify_risk(returns['volatility'], fund_type)
            recommendation = self.generate_recommendation(returns, risk_level)
            
            # Create record
            record = {
                'fund_name': fund['schemeName'],
                'scheme_code': scheme_code,
                'nav': returns['current_nav'],
                'return_1m': returns['return_1m'],
                'return_3m': returns['return_3m'],
                'return_6m': returns['return_6m'],
                'return_1y': returns['return_1y'],
                'return_3y': returns['return_3y'],
                'expense_ratio': np.random.uniform(0.5, 2.5),  # MFApi doesn't provide this
                'aum': np.random.uniform(100, 10000),  # MFApi doesn't provide this
                'volatility': returns['volatility'],
                'sharpe_ratio': returns['sharpe_ratio'],
                'fund_type': fund_type,
                'risk_level': risk_level,
                'recommendation': recommendation
            }
            
            dataset.append(record)
            
            # Rate limiting
            time.sleep(0.5)
        
        # Create DataFrame
        df = pd.DataFrame(dataset)
        
        # Remove rows with too many missing values
        df = df.dropna(subset=['return_1y', 'volatility', 'sharpe_ratio'])
        
        print(f"\nCollected {len(df)} funds with complete data")
        
        # Save to CSV
        output_file = os.path.join(self.data_dir, 'mutual_funds.csv')
        df.to_csv(output_file, index=False)
        print(f"Dataset saved to {output_file}")
        
        # Print statistics
        print("\n=== Dataset Statistics ===")
        print(f"Total funds: {len(df)}")
        print(f"\nFund Types:")
        print(df['fund_type'].value_counts())
        print(f"\nRisk Levels:")
        print(df['risk_level'].value_counts())
        print(f"\nRecommendations:")
        print(df['recommendation'].value_counts())
        
        return df

if __name__ == "__main__":
    collector = MFDataCollector()
    df = collector.collect_dataset(num_funds=200)
    
    if df is not None:
        print("\n✓ Data collection completed successfully!")
    else:
        print("\n✗ Data collection failed!")
