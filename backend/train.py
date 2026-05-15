#!/usr/bin/env python
"""
LSTM Training Script driven by config/config_*.yaml.

All architecture/optimizer/dataloader hyperparams come from the YAML; previously
they were hardcoded and the YAML was ignored. Adds gradient clipping and seeding.
"""

import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


class ESGDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class LSTM_ESG(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size // 2, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        out = self.fc1(last_output)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out.squeeze(-1)


def prepare_sequences(df, feature_columns, target_column, sequence_length):
    sequences, targets = [], []
    for company in df["company_name"].unique():
        g = df[df["company_name"] == company].sort_values("date")
        if len(g) < sequence_length + 1:
            continue
        values = g[feature_columns].values
        target_values = g[target_column].values
        for i in range(len(values) - sequence_length):
            sequences.append(values[i : i + sequence_length])
            targets.append(target_values[i + sequence_length])
    return np.array(sequences), np.array(targets)


def _load_config():
    for path in ("config/config_rtx4060.yaml", "config/config.yaml"):
        if os.path.exists(path):
            with open(path, "r") as f:
                return yaml.safe_load(f), path
    raise FileNotFoundError("No config file found in config/")


def _set_seed(seed: int, deterministic: bool, benchmark: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark


def train():
    print("=" * 60)
    print("ESG LSTM Training")
    print("=" * 60)

    config, config_path = _load_config()
    print(f"\nConfig: {config_path}")
    lstm_cfg = config["lstm"]
    system_cfg = config.get("system", {})

    # Seed + cudnn
    _set_seed(
        seed=system_cfg.get("seed", 42),
        deterministic=system_cfg.get("deterministic", False),
        benchmark=system_cfg.get("benchmark", True),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Data
    print("\nLoading data...")
    train_df = pd.read_csv("data/processed/train_data.csv")
    val_df = pd.read_csv("data/processed/val_data.csv")
    print(f"Train rows: {len(train_df)} | Val rows: {len(val_df)}")

    feature_columns = [
        "environment_score", "social_score", "governance_score",
        "total_esg_lag_1", "total_esg_lag_3", "total_esg_lag_7",
    ]
    feature_columns = [c for c in feature_columns if c in train_df.columns]
    if not feature_columns:
        raise RuntimeError("No valid feature columns in train_data.csv")
    target_column = "total_esg"

    print(f"\nFeatures ({len(feature_columns)}):")
    for i, c in enumerate(feature_columns, 1):
        print(f"  {i}. {c}")

    sequence_length = lstm_cfg.get("sequence_length", 30)
    print(f"\nPreparing sequences (length={sequence_length})...")
    X_train, y_train = prepare_sequences(train_df, feature_columns, target_column, sequence_length)
    X_val, y_val = prepare_sequences(val_df, feature_columns, target_column, sequence_length)
    print(f"Training sequences:   {len(X_train)}")
    print(f"Validation sequences: {len(X_val)}")

    if len(X_val) == 0:
        print("\n⚠ No validation sequences. Run `python preprocess.py` first or shorten sequence_length.")
        return

    # DataLoader
    batch_size = lstm_cfg.get("batch_size", 32)
    num_workers = lstm_cfg.get("num_workers", 4)
    pin_memory = lstm_cfg.get("pin_memory", True)
    persistent_workers = lstm_cfg.get("persistent_workers", False) and num_workers > 0

    train_loader = DataLoader(
        ESGDataset(X_train, y_train),
        batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        ESGDataset(X_val, y_val),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    # Model
    model = LSTM_ESG(
        input_size=len(feature_columns),
        hidden_size=lstm_cfg.get("hidden_size", 128),
        num_layers=lstm_cfg.get("num_layers", 2),
        dropout=lstm_cfg.get("dropout", 0.2),
    ).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=lstm_cfg.get("learning_rate", 1e-3),
        weight_decay=lstm_cfg.get("weight_decay", 0.0),
    )

    use_amp = lstm_cfg.get("mixed_precision", False) and device.type == "cuda"
    scaler = GradScaler("cuda") if use_amp else None
    grad_clip = lstm_cfg.get("gradient_clip", 0.0) or 0.0

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

    epochs = lstm_cfg.get("epochs", 100)
    patience = lstm_cfg.get("patience", 20)
    best_val_loss = float("inf")
    patience_counter = 0

    print("\n" + "=" * 60)
    print("Training Started...")
    print("=" * 60)

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for sequences, targets in pbar:
            sequences = sequences.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            if use_amp:
                with autocast("cuda"):
                    outputs = model(sequences)
                    loss = criterion(outputs, targets)
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(sequences)
                loss = criterion(outputs, targets)
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

            total_train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss = total_train_loss / len(train_loader)

        # Validation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for sequences, targets in val_loader:
                sequences = sequences.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                if use_amp:
                    with autocast("cuda"):
                        outputs = model(sequences)
                        loss = criterion(outputs, targets)
                else:
                    outputs = model(sequences)
                    loss = criterion(outputs, targets)
                total_val_loss += loss.item()
        val_loss = total_val_loss / len(val_loader)

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch+1}/{epochs}] train={train_loss:.4f} val={val_loss:.4f} lr={current_lr:.2e}")

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            os.makedirs("models", exist_ok=True)
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "feature_columns": feature_columns,
                "target_column": target_column,
                "sequence_length": sequence_length,
                "model_config": {
                    "input_size": len(feature_columns),
                    "hidden_size": lstm_cfg.get("hidden_size", 128),
                    "num_layers": lstm_cfg.get("num_layers", 2),
                    "dropout": lstm_cfg.get("dropout", 0.2),
                },
            }, "models/lstm_esg_best.pth")
            print(f"  ✓ Best model saved (val={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

    print("\n" + "=" * 60)
    print("Training Completed!")
    print("=" * 60)
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print("Model saved to: models/lstm_esg_best.pth")

    return model


if __name__ == "__main__":
    train()
