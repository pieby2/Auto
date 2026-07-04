import sys
import os
import torch
import numpy as np

# Add src to Python path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data import load_data, prepare_dataloaders
from src.lstm_autoencoder import LSTMAutoencoder
from src.train_lstm import train_autoencoder, get_reconstruction_errors, predict_anomalies_lstm
from src.evaluate import evaluate_predictions, plot_anomalies

def main():
    print("=== Track 3: Exploration Anomaly Detection (LSTM Autoencoder) ===")
    
    # 1. Load Data
    df = load_data()
    
    seq_len = 64
    batch_size = 128
    
    train_loader, test_loader, train_scaled, test_scaled, test_df = prepare_dataloaders(
        df, seq_len=seq_len, batch_size=batch_size, train_ratio=0.5
    )
    
    print(f"Loaded {len(df)} total records.")
    
    # 2. Train LSTM Autoencoder
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMAutoencoder(input_dim=1, hidden_dim=32, num_layers=2)
    
    # Train the model
    model = train_autoencoder(model, train_loader, num_epochs=15, lr=1e-3, device=device)
    
    # 3. Predict on Test Set
    print("Calculating reconstruction errors on test set...")
    test_errors = get_reconstruction_errors(model, test_loader, device=device)
    
    # The anomaly threshold is typically set using the train set (e.g. 99th percentile of train errors)
    # For simplicity, we calculate train errors here to find the threshold.
    print("Calculating reconstruction errors on train set to find threshold...")
    train_errors = get_reconstruction_errors(model, train_loader, device=device)
    
    # Set threshold as the 99.5th percentile of the training reconstruction error
    # since training data is mostly normal
    threshold = np.percentile(train_errors, 99.5)
    print(f"Computed Anomaly Threshold: {threshold:.4f}")
    
    pred_labels = predict_anomalies_lstm(test_errors, threshold)
    
    # We must align the true labels because the dataset loses `seq_len` items at the end
    # due to the sliding window approach. 
    # Actually, the way TimeSeriesDataset is written, it drops the LAST seq_len items.
    true_labels = test_df['is_anomaly'].values[:-seq_len]
    
    # 4. Evaluate
    evaluate_predictions(true_labels, pred_labels, model_name="LSTM Autoencoder")
    
    # 5. Plot
    plot_anomalies(test_df, pred_labels, model_name="LSTM_Autoencoder")

if __name__ == "__main__":
    main()
