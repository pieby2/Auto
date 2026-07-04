import os
import urllib.request
import pandas as pd
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv"
LABELS_URL = "https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_labels.json"
DATA_DIR = "data"

def download_data():
    """Downloads the NAB machine temperature dataset and its labels."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    csv_path = os.path.join(DATA_DIR, "machine_temperature.csv")
    labels_path = os.path.join(DATA_DIR, "labels.json")
    
    if not os.path.exists(csv_path):
        print(f"Downloading dataset from {DATA_URL}...")
        urllib.request.urlretrieve(DATA_URL, csv_path)
        
    if not os.path.exists(labels_path):
        print("Downloading anomaly labels...")
        urllib.request.urlretrieve(LABELS_URL, labels_path)
        
    return csv_path, labels_path

def load_data():
    """Loads the dataset and attaches binary anomaly labels."""
    csv_path, labels_path = download_data()
    
    # Load time series data
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Load labels
    with open(labels_path, 'r') as f:
        labels_dict = json.load(f)
        
    # The key in the NAB labels json
    nab_key = "realKnownCause/machine_temperature_system_failure.csv"
    anomaly_timestamps = labels_dict.get(nab_key, [])
    anomaly_timestamps = pd.to_datetime(anomaly_timestamps)
    
    # Create binary label column (1 = anomaly, 0 = normal)
    df['is_anomaly'] = 0
    df.loc[df['timestamp'].isin(anomaly_timestamps), 'is_anomaly'] = 1
    
    return df

def get_train_test_split(df, train_ratio=0.5):
    """Splits data sequentially into train and test sets."""
    train_size = int(len(df) * train_ratio)
    train_df = df.iloc[:train_size].copy()
    test_df = df.iloc[train_size:].copy()
    return train_df, test_df

class TimeSeriesDataset(Dataset):
    """PyTorch Dataset for time series sliding windows."""
    def __init__(self, data, seq_len):
        self.data = data
        self.seq_len = seq_len
        
    def __len__(self):
        return len(self.data) - self.seq_len
        
    def __getitem__(self, idx):
        # Return a window of sequence length
        window = self.data[idx : idx + self.seq_len]
        return torch.tensor(window, dtype=torch.float32)

def prepare_dataloaders(df, seq_len=64, batch_size=128, train_ratio=0.5):
    """Prepares standard scaled data and returns PyTorch dataloaders."""
    
    # Split into train and test
    train_size = int(len(df) * train_ratio)
    train_df = df.iloc[:train_size].copy()
    test_df = df.iloc[train_size:].copy()
    
    # Fit scaler only on training data (prevent data leakage)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[['value']].values)
    test_scaled = scaler.transform(test_df[['value']].values)
    
    # Create PyTorch datasets
    train_dataset = TimeSeriesDataset(train_scaled, seq_len)
    test_dataset = TimeSeriesDataset(test_scaled, seq_len)
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    # Don't shuffle test so we can plot anomalies sequentially
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, train_scaled, test_scaled, test_df
