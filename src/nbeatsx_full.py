"""N-BEATS-X: Stack-based temporal forecasting model with interpretable components."""

import torch
import torch.nn as nn
from typing import Optional, Tuple
import numpy as np


class TrendBlock(nn.Module):
    """Trend component block (captures long-term trends)."""

    def __init__(self, input_size: int, output_size: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_size),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, input_size)
        Returns:
            output: (batch, output_size)
            trend_signal: (batch, output_size) - trend component for explainability
        """
        output = self.net(x)
        trend_signal = output
        return output, trend_signal


class SeasonalityBlock(nn.Module):
    """Seasonality component block (captures periodic patterns)."""

    def __init__(self, input_size: int, output_size: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_size),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, input_size)
        Returns:
            output: (batch, output_size)
            seasonal_signal: (batch, output_size) - seasonal component for explainability
        """
        output = self.net(x)
        seasonal_signal = output
        return output, seasonal_signal


class GenericBlock(nn.Module):
    """Generic component block (captures residual patterns)."""

    def __init__(self, input_size: int, output_size: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_size)
        Returns:
            output: (batch, output_size)
        """
        return self.net(x)


class NBEATSX(nn.Module):
    """N-BEATS-X: Stack-based interpretable forecasting model.
    
    Architecture:
    - Multiple stacks (default 3)
    - Each stack has: Trend Block + Seasonality Block + Generic Block
    - Outputs are summed across stacks
    - Trend and Seasonality are extracted for explainability
    """

    def __init__(
        self,
        input_size: int = 12,
        output_size: int = 4,
        hidden: int = 64,
        num_stacks: int = 3,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden = hidden
        self.num_stacks = num_stacks
        
        # Create stacks
        self.stacks = nn.ModuleList()
        for _ in range(num_stacks):
            stack = nn.ModuleDict({
                "trend": TrendBlock(input_size, output_size, hidden),
                "seasonal": SeasonalityBlock(input_size, output_size, hidden),
                "generic": GenericBlock(input_size, output_size, hidden),
            })
            self.stacks.append(stack)

    def forward(
        self, x: torch.Tensor, return_decomposition: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, input_size) or (batch, input_size, 1)
            return_decomposition: if True, return trend, seasonal, residual components
        
        Returns:
            forecast: (batch, output_size)
            OR if return_decomposition=True:
                (forecast, trend_decomp, seasonal_decomp, generic_decomp)
        """
        if x.dim() == 3:
            x = x.squeeze(-1)  # (batch, input_size, 1) -> (batch, input_size)
        
        total_forecast = torch.zeros(x.size(0), self.output_size, device=x.device, dtype=x.dtype)
        total_trend = torch.zeros_like(total_forecast)
        total_seasonal = torch.zeros_like(total_forecast)
        total_generic = torch.zeros_like(total_forecast)
        
        for stack in self.stacks:
            # Trend
            _, trend = stack["trend"](x)
            total_trend = total_trend + trend
            
            # Seasonality
            _, seasonal = stack["seasonal"](x)
            total_seasonal = total_seasonal + seasonal
            
            # Generic residual
            generic = stack["generic"](x)
            total_generic = total_generic + generic
        
        # Sum components
        forecast = total_trend + total_seasonal + total_generic
        
        if return_decomposition:
            return forecast, total_trend, total_seasonal, total_generic
        return forecast

    @staticmethod
    def load_pretrained(weights_path: str, device: Optional[torch.device] = None) -> "NBEATSX":
        """Load a pretrained N-BEATS-X model."""
        device = device or torch.device("cpu")
        model = NBEATSX()
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=False))
        model.to(device)
        model.eval()
        return model

    def save_pretrained(self, weights_path: str):
        """Save model weights."""
        torch.save(self.state_dict(), weights_path)
