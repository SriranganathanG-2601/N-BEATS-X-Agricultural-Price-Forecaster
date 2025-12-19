"""Flask API for N-BEATS-X agricultural forecasting (Price & Crop Yield)."""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.nbeatsx_full import NBEATSX
from src.explainability import Explainer
from src.pipeline import DataPipeline

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Price prediction model (original)
PRICE_MODEL_PATH = "models/nbeatsx_best.pth"
price_model = NBEATSX(input_size=12, output_size=4, hidden=64, num_stacks=3)
price_model.to(device)

if Path(PRICE_MODEL_PATH).exists():
    try:
        price_model.load_state_dict(torch.load(PRICE_MODEL_PATH, map_location=device, weights_only=False))
        price_model.eval()
        print(f"✅ Loaded price prediction model from {PRICE_MODEL_PATH}")
    except Exception as e:
        print(f"⚠️ Warning: Could not load price model: {e}")
else:
    print(f"⚠️ Warning: Price model not found at {PRICE_MODEL_PATH}")

# Crop yield model (new)
CROP_MODEL_PATH = "models/nbeatsx_crop_yield.pth"
crop_model = NBEATSX(input_size=12, output_size=4, hidden=64, num_stacks=3)
crop_model.to(device)

if Path(CROP_MODEL_PATH).exists():
    try:
        crop_model.load_state_dict(torch.load(CROP_MODEL_PATH, map_location=device, weights_only=False))
        crop_model.eval()
        print(f"✅ Loaded crop yield model from {CROP_MODEL_PATH}")
    except Exception as e:
        print(f"⚠️ Warning: Could not load crop model: {e}")
else:
    print(f"⚠️ Warning: Crop model not found at {CROP_MODEL_PATH}")

# Global pipeline (for normalization)
pipeline = DataPipeline(seed=42)

# Active model flag
active_model = "price"  # 'price' or 'crop'


@app.route("/ping", methods=["GET"])
def ping():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "device": str(device),
        "active_model": active_model,
        "available_models": ["price", "crop"]
    })


@app.route("/switch-model", methods=["POST"])
def switch_model():
    """Switch between price and crop yield models.
    
    Request JSON:
    {
        "model": "price" or "crop"
    }
    
    Response JSON:
    {
        "active_model": "price",
        "message": "Switched to price prediction model"
    }
    """
    global active_model
    try:
        payload = request.get_json(force=True)
        model_choice = payload.get("model", "").lower()
        
        if model_choice not in ["price", "crop"]:
            return jsonify({
                "error": "model must be 'price' or 'crop'",
                "current_model": active_model
            }), 400
        
        active_model = model_choice
        model_name = "Price Prediction" if model_choice == "price" else "Crop Yield Prediction"
        
        return jsonify({
            "status": "ok",
            "active_model": active_model,
            "message": f"Switched to {model_name} model"
        }), 200
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    """Predict next values given a lookback window.
    
    Request JSON:
    {
        "window": [v1, v2, ..., v12],  # 12 recent values
        "model": "price" or "crop" (optional, uses active model if not specified)
    }
    
    Response JSON:
    {
        "forecast": [f1, f2, f3, f4],
        "model": "price",
        "status": "ok"
    }
    """
    try:
        payload = request.get_json(force=True)
        window = payload.get("window")
        model_choice = payload.get("model", active_model).lower()
        
        if window is None or len(window) < 12:
            return jsonify({
                "error": "provide 'window' list of at least 12 recent values"
            }), 400
        
        # Validate model choice
        if model_choice not in ["price", "crop"]:
            return jsonify({
                "error": "model must be 'price' or 'crop'",
                "current_model": active_model
            }), 400
        
        # Take last 12 if more provided
        window = window[-12:]
        arr = np.array(window, dtype=np.float32).reshape(1, 12)
        
        # Select appropriate model
        current_model = price_model if model_choice == "price" else crop_model
        
        # Forward pass
        x = torch.from_numpy(arr).to(device)
        with torch.no_grad():
            pred = current_model(x.unsqueeze(1)).cpu().numpy()  # Add feature dimension
        
        # Handle shape: might be (1, 4) or (1, seq_len, 4)
        if pred.ndim > 2:
            pred = pred[:, :, :].mean(axis=1)  # Average over sequence if needed
        elif pred.shape[0] > 1 or pred.shape[1] != 4:
            # Reshape to ensure (1, 4)
            pred = pred.flatten()[:4].reshape(1, 4)
        
        forecast = pred[0].tolist()
        
        return jsonify({
            "forecast": forecast,
            "model": model_choice,
            "status": "ok"
        }), 200
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/decompose", methods=["POST"])
def decompose():
    """Get trend/seasonality decomposition.
    
    Request JSON:
    {
        "window": [v1, v2, ..., v12],
        "model": "price" or "crop" (optional)
    }
    
    Response JSON:
    {
        "forecast": [...],
        "trend": [...],
        "seasonal": [...],
        "generic": [...],
        "model": "price"
    }
    """
    try:
        payload = request.get_json(force=True)
        window = payload.get("window")
        model_choice = payload.get("model", active_model).lower()
        
        if window is None or len(window) < 12:
            return jsonify({
                "error": "provide 'window' list of at least 12 recent values"
            }), 400
        
        # Validate model choice
        if model_choice not in ["price", "crop"]:
            return jsonify({
                "error": "model must be 'price' or 'crop'",
                "current_model": active_model
            }), 400
        
        window = window[-12:]
        arr = np.array(window, dtype=np.float32).reshape(1, 12)
        
        # Select appropriate model
        current_model = price_model if model_choice == "price" else crop_model
        
        # Get decomposition
        x = torch.from_numpy(arr).to(device)
        decomp = Explainer.decompose_nbeatsx(current_model, x, device)
        
        return jsonify({
            "forecast": decomp['forecast'][0].tolist(),
            "trend": decomp['trend'][0].tolist(),
            "seasonal": decomp['seasonal'][0].tolist(),
            "generic": decomp['generic'][0].tolist(),
            "model": model_choice,
            "status": "ok"
        }), 200
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/model-info", methods=["GET"])
def model_info():
    """Get model information."""
    current_model = price_model if active_model == "price" else crop_model
    num_params = sum(p.numel() for p in current_model.parameters())
    model_name = "Price Prediction" if active_model == "price" else "Crop Yield Prediction"
    
    return jsonify({
        "active_model": active_model,
        "model_name": f"N-BEATS-X ({model_name})",
        "input_size": 12,
        "output_size": 4,
        "num_parameters": num_params,
        "device": str(device),
        "available_models": ["price", "crop"],
        "status": "ok"
    }), 200


@app.route("/batch-predict", methods=["POST"])
def batch_predict():
    """Batch prediction endpoint.
    
    Request JSON:
    {
        "windows": [[v1, ..., v12], [v1, ..., v12], ...]
    }
    
    Response JSON:
    {
        "forecasts": [[...], [...], ...],
        "status": "ok"
    }
    """
    try:
        payload = request.get_json(force=True)
        windows = payload.get("windows")
        
        if not windows or len(windows) == 0:
            return jsonify({
                "error": "provide 'windows' list of lookback windows"
            }), 400
        
        # Stack windows
        arr = np.array(windows, dtype=np.float32)
        if arr.shape[1] < 12:
            return jsonify({
                "error": "each window must have at least 12 values"
            }), 400
        
        # Take last 12 per window if needed
        arr = arr[:, -12:]
        
        x = torch.from_numpy(arr).to(device)
        with torch.no_grad():
            pred = model(x).cpu().numpy()
        
        forecasts = pred.tolist()
        
        return jsonify({
            "forecasts": forecasts,
            "status": "ok"
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print(f"Starting Flask API on device: {device}")
    app.run(host="0.0.0.0", port=5000, debug=False)

