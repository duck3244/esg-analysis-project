"""LSTM model + scaler singleton.

`try_load()` is called at startup. After training, callers should invoke
`reload()` so subsequent /api/predict requests use the new weights.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import torch

from app.paths import (
    BACKEND_DIR,
    MODEL_PATH,
    SCALER_COLS_PATH,
    SCALER_PATH,
    TEST_CSV,
)

# Make `train` importable from backend root (sibling of app/)
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from train import ESGDataset, LSTM_ESG, prepare_sequences  # noqa: E402


class _State:
    model: Optional[LSTM_ESG] = None
    scaler = None
    scaler_cols: Optional[list] = None
    feature_columns: Optional[list] = None
    target_column: Optional[str] = None
    sequence_length: Optional[int] = None
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


_state = _State()


def is_loaded() -> bool:
    return _state.model is not None


def device_name() -> str:
    if _state.device.type == "cuda":
        return torch.cuda.get_device_name(0)
    return "cpu"


def try_load() -> bool:
    if not (MODEL_PATH.exists() and SCALER_PATH.exists()):
        return False
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    mcfg = ckpt["model_config"]
    model = LSTM_ESG(**mcfg).to(_state.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _state.model = model
    _state.feature_columns = ckpt["feature_columns"]
    _state.target_column = ckpt["target_column"]
    _state.sequence_length = ckpt["sequence_length"]
    _state.scaler = joblib.load(SCALER_PATH)
    _state.scaler_cols = (
        joblib.load(SCALER_COLS_PATH) if SCALER_COLS_PATH.exists() else None
    )
    return True


def reload() -> bool:
    _state.model = None
    return try_load()


def _inverse_target(arr: np.ndarray) -> Optional[np.ndarray]:
    if _state.scaler is None or _state.scaler_cols is None:
        return None
    if _state.target_column not in _state.scaler_cols:
        return None
    idx = _state.scaler_cols.index(_state.target_column)
    return arr * _state.scaler.scale_[idx] + _state.scaler.mean_[idx]


def predict_test() -> dict:
    """Run the loaded model on the saved test split. Returns metrics + arrays."""
    if not is_loaded():
        return {"error": "model_not_loaded"}
    if not TEST_CSV.exists():
        return {"error": "test_csv_missing"}

    test_df = pd.read_csv(TEST_CSV)
    X, y = prepare_sequences(
        test_df, _state.feature_columns, _state.target_column, _state.sequence_length
    )
    if len(X) == 0:
        return {"error": "no_sequences"}

    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from torch.utils.data import DataLoader

    loader = DataLoader(ESGDataset(X, y), batch_size=64, shuffle=False)
    preds, actuals = [], []
    with torch.no_grad():
        for sequences, targets in loader:
            sequences = sequences.to(_state.device, non_blocking=True)
            out = _state.model(sequences).cpu().numpy()
            preds.extend(out.tolist())
            actuals.extend(targets.numpy().tolist())

    preds = np.array(preds)
    actuals = np.array(actuals)

    mape_mask = np.abs(actuals) > 1e-6
    mape_std = (
        np.mean(np.abs((actuals[mape_mask] - preds[mape_mask]) / actuals[mape_mask])) * 100
        if mape_mask.any() else float("nan")
    )
    std_metrics = {
        "mse": float(mean_squared_error(actuals, preds)),
        "rmse": float(np.sqrt(mean_squared_error(actuals, preds))),
        "mae": float(mean_absolute_error(actuals, preds)),
        "r2": float(r2_score(actuals, preds)),
        "mape": float(mape_std),
    }

    preds_orig = _inverse_target(preds)
    actuals_orig = _inverse_target(actuals)
    orig_metrics = None
    if preds_orig is not None:
        m = np.abs(actuals_orig) > 1e-6
        mape_o = (
            np.mean(np.abs((actuals_orig[m] - preds_orig[m]) / actuals_orig[m])) * 100
            if m.any() else float("nan")
        )
        orig_metrics = {
            "mse": float(mean_squared_error(actuals_orig, preds_orig)),
            "rmse": float(np.sqrt(mean_squared_error(actuals_orig, preds_orig))),
            "mae": float(mean_absolute_error(actuals_orig, preds_orig)),
            "r2": float(r2_score(actuals_orig, preds_orig)),
            "mape": float(mape_o),
        }

    # Cap sample size returned to client so frontend payload stays small
    sample_n = min(200, len(preds))
    return {
        "metrics_standardized": std_metrics,
        "metrics_original": orig_metrics,
        "n_sequences": int(len(preds)),
        "samples": {
            "predicted_std": preds[:sample_n].tolist(),
            "actual_std": actuals[:sample_n].tolist(),
            "predicted_original": (preds_orig[:sample_n].tolist() if preds_orig is not None else None),
            "actual_original": (actuals_orig[:sample_n].tolist() if actuals_orig is not None else None),
        },
    }
