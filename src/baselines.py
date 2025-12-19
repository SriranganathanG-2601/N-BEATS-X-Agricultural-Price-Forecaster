"""Baseline models: Transformer-CNN and Bi-LSTM for comparison with N-BEATS-X."""

import torch
import torch.nn as nn
from typing import Optional


class TransformerCNN(nn.Module):
    """Transformer encoder + CNN decoder for time series forecasting."""

    def __init__(
        self,
        input_size: int = 12,
        output_size: int = 4,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        cnn_hidden: int = 32,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        
        # Input projection
        self.input_proj = nn.Linear(1, d_model)
        
        # Positional encoding (learnable)
        self.pos_encoding = nn.Parameter(torch.randn(1, input_size, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            batch_first=True,
            dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # CNN decoder
        self.conv1 = nn.Conv1d(d_model, cnn_hidden, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(cnn_hidden, 1, kernel_size=3, padding=1)
        
        # Linear output layer
        self.fc = nn.Linear(input_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_size) or (batch, input_size, 1)
        Returns:
            output: (batch, output_size)
        """
        if x.dim() == 3:
            x = x.squeeze(-1)  # (batch, input_size, 1) -> (batch, input_size)
        
        batch_size = x.size(0)
        
        # Project input: (batch, input_size) -> (batch, input_size, d_model)
        x = x.unsqueeze(-1)  # (batch, input_size, 1)
        x = self.input_proj(x)  # (batch, input_size, d_model)
        
        # Add positional encoding
        x = x + self.pos_encoding
        
        # Transformer
        x = self.transformer(x)  # (batch, input_size, d_model)
        
        # CNN: (batch, input_size, d_model) -> (batch, d_model, input_size)
        x = x.transpose(1, 2)  # (batch, d_model, input_size)
        x = self.conv1(x)  # (batch, cnn_hidden, input_size)
        x = self.relu(x)
        x = self.conv2(x)  # (batch, 1, input_size)
        x = x.squeeze(1)  # (batch, input_size)
        
        # FC layer to output size
        x = self.fc(x)  # (batch, output_size)
        return x


class BiLSTM(nn.Module):
    """Bidirectional LSTM for time series forecasting."""

    def __init__(
        self,
        input_size: int = 12,
        output_size: int = 4,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Input projection (if needed)
        self.input_proj = nn.Linear(1, 1)  # Identity-like for 1D input
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        
        # Output layer (BiLSTM outputs 2*hidden_size)
        self.fc = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_size) or (batch, input_size, 1)
        Returns:
            output: (batch, output_size)
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # (batch, input_size) -> (batch, input_size, 1)
        
        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: (batch, input_size, 2*hidden_size)
        
        # Use last output
        last_output = lstm_out[:, -1, :]  # (batch, 2*hidden_size)
        
        # FC layers
        output = self.fc(last_output)  # (batch, output_size)
        return output
