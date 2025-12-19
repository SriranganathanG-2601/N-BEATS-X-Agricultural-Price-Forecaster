"""Training script with full pipeline, N-BEATS-X model, and metrics logging."""

import argparse
import time
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.pipeline import DataPipeline
from src.nbeatsx_full import NBEATSX


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute forecasting metrics: RMSE, MAE, MAPE, RMSPE."""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # MAPE: Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    
    # RMSPE: Root Mean Squared Percentage Error
    rmspe = np.sqrt(np.mean(((y_true - y_pred) / (y_true + 1e-8)) ** 2)) * 100
    
    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "mape": float(mape),
        "rmspe": float(rmspe),
    }


def train(
    csv_path: str = "data/example_price_data.csv",
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-3,
    input_size: int = 12,
    output_size: int = 4,
    num_stacks: int = 3,
    hidden: int = 64,
    save_dir: str = "models",
):
    """End-to-end training pipeline."""
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    Path(save_dir).mkdir(exist_ok=True)
    
    # 1. Data pipeline
    print("\n=== Loading & Processing Data ===")
    pipeline = DataPipeline(seed=42)
    result = pipeline.process(
        csv_path,
        input_size=input_size,
        output_size=output_size,
        resample_method="mean",
        add_lag_features=True,
        add_rolling_features=True,
        add_temporal_features=True,
    )
    
    print(f"Train: {result['train_X'].shape}, Val: {result['val_X'].shape}, Test: {result['test_X'].shape}")
    
    # Create DataLoaders
    train_ds = TensorDataset(
        torch.from_numpy(result["train_X"]),
        torch.from_numpy(result["train_y"]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(result["val_X"]),
        torch.from_numpy(result["val_y"]),
    )
    test_ds = TensorDataset(
        torch.from_numpy(result["test_X"]),
        torch.from_numpy(result["test_y"]),
    )
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    # 2. Model setup
    print("\n=== Building N-BEATS-X Model ===")
    model = NBEATSX(
        input_size=input_size,
        output_size=output_size,
        hidden=hidden,
        num_stacks=num_stacks,
    )
    model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 3. Training setup
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "val_metrics": []}
    
    # 4. Training loop
    print("\n=== Training ===")
    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        history["train_loss"].append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_loss += loss.item()
                val_preds.append(pred.cpu().numpy())
                val_targets.append(y_batch.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        val_metrics = compute_metrics(val_targets, val_preds)
        history["val_loss"].append(val_loss)
        history["val_metrics"].append(val_metrics)
        
        scheduler.step(val_loss)
        
        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"RMSE: {val_metrics['rmse']:.4f} | MAE: {val_metrics['mae']:.4f} | "
                f"MAPE: {val_metrics['mape']:.2f}% | RMSPE: {val_metrics['rmspe']:.2f}%"
            )
        
        # Early stopping & checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(f"{save_dir}/nbeatsx_best.pth")
            print(f"  → Saved best model (val_loss={best_val_loss:.4f})")
    
    # 5. Evaluate on test set
    print("\n=== Test Evaluation ===")
    model.load_pretrained(f"{save_dir}/nbeatsx_best.pth", device=device)
    model.eval()
    
    test_preds, test_targets = [], []
    inference_times = []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            t0 = time.time()
            pred = model(X_batch)
            inference_times.append(time.time() - t0)
            test_preds.append(pred.cpu().numpy())
            test_targets.append(y_batch.numpy())
    
    test_preds = np.concatenate(test_preds)
    test_targets = np.concatenate(test_targets)
    test_metrics = compute_metrics(test_targets, test_preds)
    avg_inference_time = np.mean(inference_times) * 1000  # ms
    
    print(f"Test RMSE:  {test_metrics['rmse']:.4f}")
    print(f"Test MAE:   {test_metrics['mae']:.4f}")
    print(f"Test MAPE:  {test_metrics['mape']:.2f}%")
    print(f"Test RMSPE: {test_metrics['rmspe']:.2f}%")
    print(f"Avg Inference Time: {avg_inference_time:.2f} ms")
    
    # 6. Save results
    results = {
        "config": {
            "input_size": input_size,
            "output_size": output_size,
            "hidden": hidden,
            "num_stacks": num_stacks,
            "batch_size": batch_size,
            "lr": lr,
            "epochs": epochs,
        },
        "test_metrics": test_metrics,
        "inference_time_ms": avg_inference_time,
        "best_val_loss": float(best_val_loss),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # Save results as CSV
    results_flat = {
        "model": "N-BEATS-X",
        "rmse": test_metrics.get("rmse", 0),
        "mae": test_metrics.get("mae", 0),
        "mape": test_metrics.get("mape", 0),
        "rmspe": test_metrics.get("rmspe", 0),
        "inference_time_ms": avg_inference_time,
        "best_val_loss": float(best_val_loss),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "timestamp": results["timestamp"]
    }
    results_df = pd.DataFrame([results_flat])
    results_df.to_csv(f"{save_dir}/results.csv", index=False)
    
    print(f"\nResults saved to {save_dir}/results.csv")
    print(f"\n{'='*60}")
    print(f"TRAINING SUMMARY")
    print(f"{'='*60}")
    for key, value in results_flat.items():
        if isinstance(value, float):
            print(f"{key:.<40} {value:>15.4f}")
        else:
            print(f"{key:.<40} {str(value):>15}")
    print(f"{'='*60}")


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/example_price_data.csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--input-size", type=int, default=12)
    parser.add_argument("--output-size", type=int, default=4)
    parser.add_argument("--num-stacks", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=64)
    args = parser.parse_args()
    
    train(
        csv_path=args.csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        input_size=args.input_size,
        output_size=args.output_size,
        num_stacks=args.num_stacks,
        hidden=args.hidden,
    )


if __name__ == "__main__":
    cli()
