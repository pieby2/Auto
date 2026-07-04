import pandas as pd
from sklearn.ensemble import IsolationForest
import numpy as np

def extract_features(df):
    """Extracts basic time-series features for the baseline model."""
    df = df.copy()
    # Simple rolling window features to capture some local context
    df['rolling_mean_5'] = df['value'].rolling(window=5, min_periods=1).mean()
    df['rolling_std_5'] = df['value'].rolling(window=5, min_periods=1).std().fillna(0)
    
    # Hour of day can capture diurnal cycles
    df['hour'] = df['timestamp'].dt.hour
    
    features = df[['value', 'rolling_mean_5', 'rolling_std_5', 'hour']].values
    return features

def train_isolation_forest(train_df):
    """Trains an Isolation Forest model on the training data."""
    print("Training Isolation Forest baseline...")
    features = extract_features(train_df)
    
    # Contamination is an estimate of the percentage of anomalies
    model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    model.fit(features)
    
    return model

def predict_anomalies(model, df):
    """Predicts anomalies using the trained model (-1 means anomaly)."""
    features = extract_features(df)
    
    # isolation forest returns 1 for normal, -1 for anomaly
    preds = model.predict(features)
    
    # Convert to standard 0 for normal, 1 for anomaly
    binary_preds = np.where(preds == -1, 1, 0)
    return binary_preds
