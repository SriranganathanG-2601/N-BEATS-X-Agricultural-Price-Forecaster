"""Explainability module: decomposition and feature importance analysis."""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple
import matplotlib.pyplot as plt


class Explainer:
    """Explainability for N-BEATS-X and baselines."""

    @staticmethod
    def decompose_nbeatsx(
        model: nn.Module,
        x: torch.Tensor,
        device: torch.device,
    ) -> Dict[str, np.ndarray]:
        """Extract trend and seasonality decomposition from N-BEATS-X.
        
        Args:
            model: N-BEATS-X model
            x: input tensor (batch, input_size) or (batch, input_size, 1)
            device: torch device
        
        Returns:
            dict with keys: forecast, trend, seasonal, generic
        """
        model.eval()
        with torch.no_grad():
            if x.dim() == 2:
                x_device = x.to(device)
            else:
                x_device = x.squeeze(-1).to(device)
            
            forecast, trend, seasonal, generic = model(x_device, return_decomposition=True)
        
        return {
            "forecast": forecast.cpu().numpy(),
            "trend": trend.cpu().numpy(),
            "seasonal": seasonal.cpu().numpy(),
            "generic": generic.cpu().numpy(),
        }

    @staticmethod
    def feature_importance_gradient(
        model: nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
        device: torch.device,
    ) -> np.ndarray:
        """Compute input gradient-based feature importance (simple gradient method).
        
        Args:
            model: forecasting model
            x: input tensor (batch, input_size) or (batch, input_size, 1)
            y: target tensor (batch, output_size)
            device: torch device
        
        Returns:
            importance scores shape (input_size,)
        """
        model.eval()
        if x.dim() == 2:
            x_var = x.clone().to(device).requires_grad_(True)
        else:
            x_var = x.squeeze(-1).clone().to(device).requires_grad_(True)
        
        y_device = y.to(device)
        
        # Forward pass
        pred = model(x_var)
        
        # Compute loss
        loss = ((pred - y_device) ** 2).mean()
        
        # Backward pass
        loss.backward()
        
        # Gradient magnitude as importance
        importance = x_var.grad.abs().mean(dim=0).cpu().numpy()
        
        return importance

    @staticmethod
    def plot_decomposition(
        forecast: np.ndarray,
        trend: np.ndarray,
        seasonal: np.ndarray,
        generic: np.ndarray,
        title: str = "N-BEATS-X Decomposition",
        figsize: Tuple[int, int] = (12, 6),
    ) -> plt.Figure:
        """Plot decomposition components.
        
        Args:
            forecast: (output_size,) array
            trend: (output_size,) array
            seasonal: (output_size,) array
            generic: (output_size,) array
            title: plot title
            figsize: figure size
        
        Returns:
            matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        x_axis = np.arange(len(forecast))
        
        axes[0, 0].plot(x_axis, forecast, marker='o', label='Forecast')
        axes[0, 0].set_title('Final Forecast')
        axes[0, 0].set_ylabel('Price')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(x_axis, trend, marker='s', color='orange', label='Trend')
        axes[0, 1].set_title('Trend Component')
        axes[0, 1].set_ylabel('Trend')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(x_axis, seasonal, marker='^', color='green', label='Seasonality')
        axes[1, 0].set_title('Seasonal Component')
        axes[1, 0].set_ylabel('Seasonality')
        axes[1, 0].set_xlabel('Time Step')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(x_axis, generic, marker='d', color='red', label='Generic/Residual')
        axes[1, 1].set_title('Generic Component')
        axes[1, 1].set_ylabel('Generic')
        axes[1, 1].set_xlabel('Time Step')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig

    @staticmethod
    def plot_feature_importance(
        importance: np.ndarray,
        feature_names: list = None,
        title: str = "Feature Importance",
        figsize: Tuple[int, int] = (10, 4),
    ) -> plt.Figure:
        """Plot feature importance.
        
        Args:
            importance: (input_size,) array
            feature_names: list of feature names
            title: plot title
            figsize: figure size
        
        Returns:
            matplotlib figure
        """
        if feature_names is None:
            feature_names = [f"lag_{i}" for i in range(len(importance))]
        
        fig, ax = plt.subplots(figsize=figsize)
        idx = np.argsort(importance)[::-1]
        ax.barh(np.array(feature_names)[idx], importance[idx])
        ax.set_xlabel('Importance (Gradient Magnitude)')
        ax.set_title(title)
        plt.tight_layout()
        
        return fig
