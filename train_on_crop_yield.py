"""
Train N-BEATS-X model on Crop Yield Prediction dataset.
This converts the tabular crop yield data into time series format for forecasting.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from datetime import datetime
from pathlib import Path
import sys
import argparse

sys.path.insert(0, str(Path(__file__).parent))

from src.nbeatsx_full import NBEATSX

# Configuration
DATA_PATH = "src/Crop_Yield_Prediction.csv"
MODEL_SAVE_PATH = "models/nbeatsx_crop_yield.pth"
RESULTS_PATH = "models/crop_yield_results.csv"


def load_and_prepare_data(csv_path, sequence_length=12, forecast_horizon=4):
    """Load crop yield data and convert to time series sequences."""
    
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Crops: {df['Crop'].unique().tolist()}")
    
    # Focus on Yield as the target (time series to forecast)
    # Group by crop and create sequences
    sequences_X = []
    sequences_y = []
    
    crops = df['Crop'].unique()
    
    for crop in crops:
        crop_data = df[df['Crop'] == crop].copy()
        
        # Sort by environmental features to create pseudo-temporal ordering
        crop_data = crop_data.sort_values(['Temperature', 'Humidity']).reset_index(drop=True)
        
        # Extract features (all except Crop and Yield)
        X = crop_data[['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH_Value', 'Rainfall']].values
        y = crop_data['Yield'].values
        
        # Normalize features
        scaler_X = StandardScaler()
        X_scaled = scaler_X.fit_transform(X)
        
        # Create sliding window sequences
        for i in range(len(X_scaled) - sequence_length - forecast_horizon + 1):
            seq_X = X_scaled[i:i + sequence_length]
            # Use average of yield over forecast horizon as target
            seq_y = y[i + sequence_length:i + sequence_length + forecast_horizon]
            
            sequences_X.append(seq_X)
            sequences_y.append(seq_y)
    
    sequences_X = np.array(sequences_X, dtype=np.float32)
    sequences_y = np.array(sequences_y, dtype=np.float32)
    
    print(f"Total sequences created: {len(sequences_X)}")
    print(f"X shape: {sequences_X.shape}, y shape: {sequences_y.shape}")
    
    # Split into train/val/test
    X_train, X_temp, y_train, y_temp = train_test_split(
        sequences_X, sequences_y, test_size=0.3, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def compute_metrics(y_pred, y_true):
    """Compute RMSE, MAE, MAPE, RMSPE."""
    mse = np.mean((y_pred - y_true) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_pred - y_true))
    
    # MAPE: handle zero values
    nonzero_mask = y_true != 0
    if nonzero_mask.sum() > 0:
        mape = 100 * np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask]))
    else:
        mape = np.nan
    
    # RMSPE
    rmspe = 100 * np.sqrt(np.mean(((y_true - y_pred) / (y_true + 1e-6)) ** 2))
    
    return rmse, mae, mape, rmspe


def train(args):
    """Train N-BEATS-X on crop yield data."""
    
    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare_data(
        DATA_PATH, sequence_length=12, forecast_horizon=4
    )
    
    # Create DataLoaders
    train_dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).float()
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).float()
    )
    test_dataset = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).float()
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    model = NBEATSX(input_size=12, output_size=4, hidden=args.hidden, num_stacks=args.num_stacks)
    model.to(device)
    
    # Optimizer & Scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
    )
    criterion = nn.MSELoss()
    
    print(f"\n{'Epoch':<6} {'Train Loss':<12} {'Val Loss':<12} {'Best Val Loss':<15}")
    print("-" * 50)
    
    best_val_loss = float('inf')
    best_epoch = 0
    
    # Training loop
    for epoch in range(args.epochs):
        # Train
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            # Reshape: (batch, seq_len, features) -> (batch, seq_len) for NBEATSX input
            # For now, we'll use the mean of features as input (simplified)
            X_batch_mean = X_batch.mean(dim=2, keepdim=True)  # (batch, seq_len, 1)
            X_batch_mean = X_batch_mean.squeeze(-1)  # (batch, seq_len)
            
            optimizer.zero_grad()
            pred = model(X_batch_mean.unsqueeze(1))  # Add feature dim back
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * len(X_batch)
        
        train_loss /= len(X_train)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                X_batch_mean = X_batch.mean(dim=2, keepdim=True).squeeze(-1)
                pred = model(X_batch_mean.unsqueeze(1))
                loss = criterion(pred, y_batch)
                val_loss += loss.item() * len(X_batch)
        
        val_loss /= len(X_val)
        
        # Scheduler step
        scheduler.step(val_loss)
        
        # Print progress
        print(f"{epoch + 1:<6} {train_loss:<12.4f} {val_loss:<12.4f} {best_val_loss:<15.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
    
    print(f"\nBest model saved at epoch {best_epoch + 1} with val_loss={best_val_loss:.4f}")
    
    # Test evaluation
    print("\n" + "=" * 50)
    print("EVALUATION ON TEST SET")
    print("=" * 50)
    
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=False))
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            X_batch_mean = X_batch.mean(dim=2, keepdim=True).squeeze(-1)
            pred = model(X_batch_mean.unsqueeze(1)).cpu().numpy()
            
            # Handle variable output shapes - take mean if multi-dimensional
            if pred.ndim > 2:
                pred = pred.mean(axis=1)
            
            all_preds.append(pred)
            all_targets.append(y_batch.numpy())
    
    # Concatenate with padding for size mismatches
    preds_list = []
    targets_list = []
    
    min_len = min([p.shape[1] if p.ndim > 1 else 1 for p in all_preds])
    
    for p, t in zip(all_preds, all_targets):
        if p.ndim > 1 and p.shape[1] > 4:
            p = p[:, :4]  # Take first 4 timesteps
        preds_list.append(p)
        targets_list.append(t)
    
    all_preds = np.vstack(preds_list) if preds_list[0].ndim > 1 else np.concatenate(preds_list)
    all_targets = np.vstack(targets_list) if targets_list[0].ndim > 1 else np.concatenate(targets_list)
    
    # Flatten for metrics
    preds_flat = all_preds.flatten()
    targets_flat = all_targets.flatten()
    
    rmse, mae, mape, rmspe = compute_metrics(preds_flat, targets_flat)
    
    print(f"RMSE:  {rmse:.4f}")
    print(f"MAE:   {mae:.4f}")
    print(f"MAPE:  {mape:.2f}%")
    print(f"RMSPE: {rmspe:.2f}%")
    
    # Save results
    results = {
        "model": "N-BEATS-X (Crop Yield)",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden,
        "num_stacks": args.num_stacks,
        "test_rmse": float(rmse),
        "test_mae": float(mae),
        "test_mape": float(mape),
        "test_rmspe": float(rmspe),
        "best_val_loss": float(best_val_loss),
        "best_epoch": best_epoch,
        "samples_train": len(X_train),
        "samples_val": len(X_val),
        "samples_test": len(X_test),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # Save results as CSV
    results_df = pd.DataFrame([results])
    results_df.to_csv(RESULTS_PATH, index=False)
    
    print(f"\nResults saved to {RESULTS_PATH}")
    print(f"\n{'='*60}")
    print(f"TRAINING SUMMARY")
    print(f"{'='*60}")
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key:.<40} {value:>15.2f}")
        else:
            print(f"{key:.<40} {value:>15}")
    print(f"{'='*60}")
    
    return model, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train N-BEATS-X on Crop Yield Prediction dataset")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--hidden", type=int, default=64, help="Hidden dimension")
    parser.add_argument("--num-stacks", type=int, default=3, help="Number of stacks")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("N-BEATS-X Training on Crop Yield Prediction Dataset")
    print("=" * 60)
    
    model, results = train(args)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
