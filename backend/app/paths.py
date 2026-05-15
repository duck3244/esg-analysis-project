"""Resolve paths relative to backend/ regardless of where uvicorn is launched."""

from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BACKEND_DIR / "data" / "raw"
DATA_PROCESSED = BACKEND_DIR / "data" / "processed"
MODELS_DIR = BACKEND_DIR / "models"
OUTPUTS_DIR = BACKEND_DIR / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
VIZ_DIR = OUTPUTS_DIR / "visualizations"

MODEL_PATH = MODELS_DIR / "lstm_esg_best.pth"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
SCALER_COLS_PATH = MODELS_DIR / "scaler_columns.pkl"
RAW_CSV = DATA_RAW / "esg_timeseries.csv"
TRAIN_CSV = DATA_PROCESSED / "train_data.csv"
VAL_CSV = DATA_PROCESSED / "val_data.csv"
TEST_CSV = DATA_PROCESSED / "test_data.csv"
