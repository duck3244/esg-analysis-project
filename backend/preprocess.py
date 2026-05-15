"""
ESG Data Preprocessing with Proper Normalization

Features:
- lag(1,3,7) / rolling(3,7) features per company
- Drops first MAX_LAG rows per company so lag features aren't filled from the future (bfill)
- StandardScaler is fit on TRAIN only (no leakage)
- Two split strategies via config (`data.split_strategy`):
    * "company" (default): each company goes entirely into train/val/test — tests cross-company generalization
    * "time":              each company's timeline is split — tests future-horizon forecasting
"""

import os

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler


MAX_LAG = 7  # largest lag in lag_features below


def _load_config():
    for path in ("config/config_rtx4060.yaml", "config/config.yaml"):
        if os.path.exists(path):
            with open(path, "r") as f:
                return yaml.safe_load(f)
    return {}


def _split_by_company(df, ratios):
    companies = df["company_name"].unique()
    n = len(companies)
    t_end = int(n * ratios[0])
    v_end = int(n * (ratios[0] + ratios[1]))
    train_c, val_c, test_c = companies[:t_end], companies[t_end:v_end], companies[v_end:]
    return (
        df[df["company_name"].isin(train_c)].copy(),
        df[df["company_name"].isin(val_c)].copy(),
        df[df["company_name"].isin(test_c)].copy(),
        {"train": list(train_c), "val": list(val_c), "test": list(test_c)},
    )


def _split_by_time(df, ratios):
    """Per-company chronological split. Tests future-horizon prediction."""
    train_parts, val_parts, test_parts = [], [], []
    for company, g in df.groupby("company_name"):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        t_end = int(n * ratios[0])
        v_end = int(n * (ratios[0] + ratios[1]))
        train_parts.append(g.iloc[:t_end])
        val_parts.append(g.iloc[t_end:v_end])
        test_parts.append(g.iloc[v_end:])
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(val_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
        {"strategy": "time", "ratios": ratios},
    )


def preprocess_esg_data():
    print("=" * 60)
    print("ESG Data Preprocessing with Normalization")
    print("=" * 60)

    config = _load_config()
    data_cfg = config.get("data", {})
    split_strategy = data_cfg.get("split_strategy", "company")
    ratios = data_cfg.get("split_ratios", [0.7, 0.15, 0.15])

    # 1. Load
    print("\n1. Loading data...")
    df = pd.read_csv("data/raw/esg_timeseries.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["company_name", "date"]).reset_index(drop=True)
    print(f"   Loaded {len(df)} records")

    # 2. Fill missing values on raw numeric cols
    print("\n2. Handling missing values...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].ffill().bfill()
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

    # 3. Time features
    print("\n3. Creating time features...")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter

    esg_columns = ["environment_score", "social_score", "governance_score", "total_esg"]

    # 4. Lag features (per company)
    print("\n4. Creating lag features...")
    for col in esg_columns:
        if col in df.columns:
            for lag in [1, 3, 7]:
                df[f"{col}_lag_{lag}"] = df.groupby("company_name")[col].shift(lag)

    # 5. Rolling features (per company)
    print("\n5. Creating rolling features...")
    for col in esg_columns:
        if col in df.columns:
            for window in [3, 7]:
                df[f"{col}_rolling_mean_{window}"] = df.groupby("company_name")[col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).mean()
                )

    # 6. Drop first MAX_LAG rows per company so lag NaNs aren't bfilled from the future.
    # Previously these were filled with bfill/0 in standardized space — gave the model a fake signal.
    before = len(df)
    head_idx = df.groupby("company_name").head(MAX_LAG).index
    df = df.drop(head_idx).reset_index(drop=True)
    print(f"\n6. Dropped first {MAX_LAG} rows per company "
          f"({before - len(df)} rows removed; {len(df)} remain)")

    # Defensively re-fill within company in case any NaN slipped through
    df[list(numeric_cols)] = (
        df.groupby("company_name")[list(numeric_cols)]
        .transform(lambda x: x.ffill().bfill())
    )

    # 7. Split
    print(f"\n7. Splitting data (strategy={split_strategy}, ratios={ratios})...")
    if split_strategy == "time":
        train_df, val_df, test_df, info = _split_by_time(df, ratios)
        print(f"   Per-company time split. Train/Val/Test rows: {len(train_df)}/{len(val_df)}/{len(test_df)}")
    else:
        train_df, val_df, test_df, info = _split_by_company(df, ratios)
        print(f"   Train companies: {len(info['train'])}")
        print(f"   Val   companies: {len(info['val'])}")
        print(f"   Test  companies: {len(info['test'])}")

    # 8. Normalize: fit on TRAIN only
    print("\n8. Normalizing features (fit on train only)...")
    normalize_columns = [
        "environment_score", "social_score", "governance_score", "total_esg",
        "carbon_emissions", "energy_consumption", "employee_satisfaction", "board_diversity",
    ]
    for col in df.columns:
        if ("_lag_" in col or "_rolling_" in col) and col not in normalize_columns:
            normalize_columns.append(col)
    normalize_columns = [c for c in normalize_columns if c in df.columns]
    print(f"   Normalizing {len(normalize_columns)} features")

    scaler = StandardScaler()
    train_df[normalize_columns] = scaler.fit_transform(train_df[normalize_columns])
    if len(val_df) > 0:
        val_df[normalize_columns] = scaler.transform(val_df[normalize_columns])
    if len(test_df) > 0:
        test_df[normalize_columns] = scaler.transform(test_df[normalize_columns])

    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    # Save normalize_columns alongside scaler so downstream (evaluator, inference)
    # can inverse_transform without guessing column order.
    joblib.dump(normalize_columns, "models/scaler_columns.pkl")
    print("   ✓ Scaler saved (fit on train only)")

    # 9. Save
    print("\n9. Saving processed data...")
    os.makedirs("data/processed", exist_ok=True)
    train_df.to_csv("data/processed/train_data.csv", index=False)
    val_df.to_csv("data/processed/val_data.csv", index=False)
    test_df.to_csv("data/processed/test_data.csv", index=False)

    print("\n" + "=" * 60)
    print("Preprocessing Completed!")
    print("=" * 60)
    print(f"Train samples: {len(train_df)}")
    print(f"Val   samples: {len(val_df)}")
    print(f"Test  samples: {len(test_df)}")
    print(f"\n✓ Normalized features: {len(normalize_columns)}")
    print(f"✓ Scaler saved to: models/scaler.pkl")

    return train_df, val_df, test_df


if __name__ == "__main__":
    preprocess_esg_data()
