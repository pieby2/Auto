import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    """
    A simple LSTM-based Autoencoder for time series anomaly detection.
    It compresses the input sequence into a hidden state and then tries to reconstruct it.
    """
    def __init__(self, input_dim=1, hidden_dim=64, num_layers=2):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Encoder: takes sequence and outputs compressed hidden representation
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Decoder: takes compressed representation and reconstructs sequence
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Output layer maps back to original input dimension
        self.output_layer = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        seq_len = x.size(1)
        
        # Encode
        _, (hidden, cell) = self.encoder(x)
        
        # The hidden state from the last layer is our context vector
        # hidden shape: (num_layers, batch_size, hidden_dim)
        context = hidden[-1].unsqueeze(1) # shape: (batch_size, 1, hidden_dim)
        
        # We repeat the context vector for each time step in the sequence
        repeated_context = context.repeat(1, seq_len, 1) # shape: (batch_size, seq_len, hidden_dim)
        
        # Decode
        decoded, _ = self.decoder(repeated_context)
        
        # Reconstruct
        reconstruction = self.output_layer(decoded)
        
        return reconstruction
