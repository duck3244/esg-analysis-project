import subprocess
import sys

import pandas as pd
from fastapi import APIRouter, HTTPException, UploadFile

from app.paths import (
    BACKEND_DIR,
    DATA_PROCESSED,
    DATA_RAW,
    RAW_CSV,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
)

router = APIRouter()


@router.post("/upload")
async def upload(file: UploadFile):
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only .csv files are accepted")
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    content = await file.read()
    RAW_CSV.write_bytes(content)
    df = pd.read_csv(RAW_CSV)
    return {
        "saved_to": str(RAW_CSV.relative_to(BACKEND_DIR)),
        "rows": len(df),
        "columns": df.columns.tolist(),
        "companies": int(df["company_name"].nunique()) if "company_name" in df else None,
    }


@router.post("/preprocess")
def run_preprocess():
    """Run preprocess.py as a subprocess so logging/stdout matches CLI behavior."""
    if not RAW_CSV.exists():
        raise HTTPException(400, "No raw CSV present — upload one first")
    proc = subprocess.run(
        [sys.executable, "-u", "preprocess.py"],
        cwd=BACKEND_DIR, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise HTTPException(500, f"preprocess failed:\n{proc.stdout}\n{proc.stderr}")
    return {
        "status": "ok",
        "train_rows": _row_count(TRAIN_CSV),
        "val_rows": _row_count(VAL_CSV),
        "test_rows": _row_count(TEST_CSV),
        "log_tail": "\n".join(proc.stdout.splitlines()[-15:]),
    }


@router.get("/summary")
def summary():
    out = {
        "raw": _csv_meta(RAW_CSV),
        "train": _csv_meta(TRAIN_CSV),
        "val": _csv_meta(VAL_CSV),
        "test": _csv_meta(TEST_CSV),
        "processed_dir": str(DATA_PROCESSED.relative_to(BACKEND_DIR)),
    }
    return out


def _row_count(p) -> int | None:
    if not p.exists():
        return None
    return sum(1 for _ in p.open()) - 1


def _csv_meta(p):
    if not p.exists():
        return None
    df = pd.read_csv(p, nrows=0)
    nrows = _row_count(p)
    return {"rows": nrows, "columns": df.columns.tolist()}
