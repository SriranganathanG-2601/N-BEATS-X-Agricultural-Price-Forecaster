import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from src.data_loader import load_synthetic_series
from src.nbeatsx import NBEATSX
import numpy as np


def prepare_windows(series, input_size=12, output_size=4):
    arr = series.values.squeeze() if hasattr(series, 'values') else np.array(series)
    X, y = [], []
    for i in range(len(arr) - input_size - output_size + 1):
        X.append(arr[i : i + input_size])
        y.append(arr[i + input_size : i + input_size + output_size])
    X = np.stack(X)
    y = np.stack(y)
    return X.astype(np.float32), y.astype(np.float32)


def train_demo(epochs=5, lr=1e-3):
    df = load_synthetic_series(n_series=1, n_steps=300)
    series = df.iloc[:, 0]
    input_size = 12
    output_size = 4
    X, y = prepare_windows(series, input_size=input_size, output_size=output_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NBEATSX(input_size=input_size, output_size=output_size)
    model.to(device)

    X_t = torch.from_numpy(X).to(device)
    y_t = torch.from_numpy(y).to(device)

    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        opt.zero_grad()
        out = model(X_t)
        loss = loss_fn(out, y_t)
        loss.backward()
        opt.step()
        dt = time.time() - t0
        print(f"Epoch {epoch}/{epochs} - loss={loss.item():.4f} - {dt:.2f}s")

    # save demo weights
    torch.save(model.state_dict(), "models/demo_nbeatsx.pth")
    print("Saved demo model to models/demo_nbeatsx.pth")


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    train_demo(epochs=args.epochs)


if __name__ == "__main__":
    cli()
