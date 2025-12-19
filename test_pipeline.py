"""Test script for data pipeline."""

from src.pipeline import DataPipeline
import os

def test_pipeline():
    """Test end-to-end data pipeline."""
    pipeline = DataPipeline(seed=42)
    
    csv_path = "data/example_price_data.csv"
    
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found")
        return False
    
    print("Testing DataPipeline...")
    print(f"Loading CSV from: {csv_path}")
    
    # Process with default settings
    result = pipeline.process(
        csv_path,
        input_size=12,
        output_size=4,
        resample_method="mean",
        add_lag_features=True,
        add_rolling_features=True,
        add_temporal_features=True,
        normalize_data=True,
    )
    
    # Print results
    print("\n=== Pipeline Output ===")
    print(f"Train: X.shape={result['train_X'].shape}, y.shape={result['train_y'].shape}")
    print(f"Val:   X.shape={result['val_X'].shape}, y.shape={result['val_y'].shape}")
    print(f"Test:  X.shape={result['test_X'].shape}, y.shape={result['test_y'].shape}")
    print(f"\nMetadata:")
    for k, v in result["metadata"].items():
        print(f"  {k}: {v}")
    
    # Sanity checks
    assert result['train_X'].shape[0] > 0, "No training samples"
    assert result['train_X'].shape[1] == 12, f"Expected input_size=12, got {result['train_X'].shape[1]}"
    assert result['train_y'].shape[1] == 4, f"Expected output_size=4, got {result['train_y'].shape[1]}"
    assert result['val_X'].shape[0] > 0, "No validation samples"
    assert result['test_X'].shape[0] > 0, "No test samples"
    
    print("\n✓ All pipeline tests passed!")
    return True

if __name__ == "__main__":
    test_pipeline()
