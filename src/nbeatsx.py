import torch
import torch.nn as nn
from typing import Optional


class NBEATSX(nn.Module):
    """Placeholder lightweight NBEATS-X style module for scaffold.

    This is NOT the full N-BEATS-X implementation. It provides a tiny, fast model
    to allow training/inference flow to be developed. We'll replace this with the
    full stack-based blocks (trend/seasonality/generic) in the next iteration.
    """

    def __init__(self, input_size: int = 12, output_size: int = 4, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @staticmethod
    def load_demo_model(device: Optional[torch.device] = None):
        device = device or torch.device("cpu")
        model = NBEATSX()
        model.to(device)
        return model
