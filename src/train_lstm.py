import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

def train_autoencoder(model, train_loader, num_epochs=15, lr=1e-3, device='cpu'):
    """Trains the LSTM autoencoder to reconstruct normal data."""
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    print(f"Training LSTM Autoencoder on {device}...")
    
    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        
        for batch in pbar:
            batch = batch.to(device)
            
            optimizer.zero_grad()
            reconstruction = model(batch)
            
            loss = criterion(reconstruction, batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch.size(0)
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        avg_loss = epoch_loss / len(train_loader.dataset)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
        
    return model

def get_reconstruction_errors(model, dataloader, device='cpu'):
    """Calculates MSE reconstruction error for each sequence."""
    model.eval()
    errors = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Calculating Errors"):
            batch = batch.to(device)
            reconstruction = model(batch)
            
            # Calculate MSE per sequence (average over seq_len and input_dim)
            mse = torch.mean((reconstruction - batch)**2, dim=[1, 2])
            errors.extend(mse.cpu().numpy())
            
    return np.array(errors)

def predict_anomalies_lstm(errors, threshold):
    """Predicts anomalies based on an error threshold."""
    return (errors > threshold).astype(int)
