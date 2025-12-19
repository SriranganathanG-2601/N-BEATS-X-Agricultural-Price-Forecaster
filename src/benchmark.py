"""Benchmark: Train and compare N-BEATS-X, Transformer-CNN, and Bi-LSTM."""

import argparse
import time
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.pipeline import DataPipeline
from src.nbeatsx_full import NBEATSX
from src.baselines import TransformerCNN, BiLSTM


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute forecasting metrics: RMSE, MAE, MAPE, RMSPE."""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    rmspe = np.sqrt(np.mean(((y_true - y_pred) / (y_true + 1e-8)) ** 2)) * 100
    
    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "mape": float(mape),
        "rmspe": float(rmspe),
    }


def train_and_evaluate(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 20,
    lr: float = 1e-3,
) -> dict:
    """Train a single model and return results."""
    print(f"\n=== Training {model_name} ===")
    
    model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    
    best_val_loss = float("inf")
    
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
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        scheduler.step(val_loss)
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch:3d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
    
    # Test evaluation
    print(f"Evaluating {model_name} on test set...")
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
    
    return {
        "model": model_name,
        "params": sum(p.numel() for p in model.parameters()),
        "test_metrics": test_metrics,
        "inference_time_ms": avg_inference_time,
        "best_val_loss": float(best_val_loss),
    }


def benchmark(
    csv_path: str = "data/example_price_data.csv",
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-3,
    input_size: int = 12,
    output_size: int = 4,
):
    """Benchmark all three models."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data pipeline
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
    
    results = []
    
    # 1. N-BEATS-X
    model_nbeatsx = NBEATSX(
        input_size=input_size,
        output_size=output_size,
        hidden=64,
        num_stacks=3,
    )
    res1 = train_and_evaluate(
        model_nbeatsx, "N-BEATS-X", train_loader, val_loader, test_loader, device, epochs, lr
    )
    results.append(res1)
    
    # 2. Transformer-CNN
    model_tfcnn = TransformerCNN(
        input_size=input_size,
        output_size=output_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        cnn_hidden=32,
    )
    res2 = train_and_evaluate(
        model_tfcnn, "Transformer-CNN", train_loader, val_loader, test_loader, device, epochs, lr
    )
    results.append(res2)
    
    # 3. Bi-LSTM
    model_bilstm = BiLSTM(
        input_size=input_size,
        output_size=output_size,
        hidden_size=64,
        num_layers=2,
    )
    res3 = train_and_evaluate(
        model_bilstm, "Bi-LSTM", train_loader, val_loader, test_loader, device, epochs, lr
    )
    results.append(res3)
    
    # Print comparison
    print("\n" + "="*80)
    print("BENCHMARK RESULTS")
    print("="*80)
    for res in results:
        print(f"\n{res['model']}:")
        print(f"  Parameters: {res['params']:,}")
        print(f"  Test RMSE:  {res['test_metrics']['rmse']:.4f}")
        print(f"  Test MAE:   {res['test_metrics']['mae']:.4f}")
        print(f"  Test MAPE:  {res['test_metrics']['mape']:.2f}%")
        print(f"  Test RMSPE: {res['test_metrics']['rmspe']:.2f}%")
        print(f"  Inference:  {res['inference_time_ms']:.2f} ms")
    
    # Comparison summary
    print("\n" + "="*80)
    print("COMPARISON (N-BEATS-X vs Baselines):")
    print("="*80)
    nbeatsx_rmse = results[0]['test_metrics']['rmse']
    tfcnn_rmse = results[1]['test_metrics']['rmse']
    bilstm_rmse = results[2]['test_metrics']['rmse']
    
    tfcnn_rmse_diff = ((tfcnn_rmse - nbeatsx_rmse) / nbeatsx_rmse) * 100
    bilstm_rmse_diff = ((bilstm_rmse - nbeatsx_rmse) / nbeatsx_rmse) * 100
    
    nbeatsx_inf = results[0]['inference_time_ms']
    tfcnn_inf = results[1]['inference_time_ms']
    bilstm_inf = results[2]['inference_time_ms']
    
    tfcnn_inf_diff = ((tfcnn_inf - nbeatsx_inf) / nbeatsx_inf) * 100
    bilstm_inf_diff = ((bilstm_inf - nbeatsx_inf) / nbeatsx_inf) * 100
    
    print(f"\nRMSE Improvement (lower is better):")
    print(f"  N-BEATS-X vs Transformer-CNN: {tfcnn_rmse_diff:+.1f}%")
    print(f"  N-BEATS-X vs Bi-LSTM: {bilstm_rmse_diff:+.1f}%")
    
    print(f"\nInference Speed (lower is better):")
    print(f"  N-BEATS-X vs Transformer-CNN: {tfcnn_inf_diff:+.1f}%")
    print(f"  N-BEATS-X vs Bi-LSTM: {bilstm_inf_diff:+.1f}%")
    
    # Save results as CSV
    Path("models").mkdir(exist_ok=True)
    results["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results_df = pd.DataFrame([results])
    results_df.to_csv("models/benchmark_results.csv", index=False)
    
    print(f"\n{'='*70}")
    print(f"BENCHMARK RESULTS SAVED TO: models/benchmark_results.csv")
    print(f"{'='*70}")
    print(f"\nDetailed Results:")
    for key, value in results.items():
        if isinstance(value, (int, float)):
            if 'time' in key.lower() or 'speed' in key.lower():
                print(f"  {key:.<50} {value:>12.4f} ms")
            else:
                print(f"  {key:.<50} {value:>12.4f}")
        else:
            print(f"  {key:.<50} {str(value):>12}")
    print(f"{'='*70}")


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/example_price_data.csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--input-size", type=int, default=12)
    parser.add_argument("--output-size", type=int, default=4)
    args = parser.parse_args()
    
    benchmark(
        csv_path=args.csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        input_size=args.input_size,
        output_size=args.output_size,
    )


if __name__ == "__main__":
    cli()
