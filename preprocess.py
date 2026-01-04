"""
Fixed ESG Data Preprocessing with Proper Normalization
Ensures sufficient validation data for sequence generation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os


def preprocess_esg_data():
    """전체 전처리 프로세스 (정규화 포함)"""
    
    print("="*60)
    print("ESG Data Preprocessing with Normalization")
    print("="*60)
    
    # 1. 데이터 로드
    print("\n1. Loading data...")
    df = pd.read_csv("data/raw/esg_timeseries.csv")
    df['date'] = pd.to_datetime(df['date'])
    print(f"   Loaded {len(df)} records")
    
    # 2. 결측치 처리
    print("\n2. Handling missing values...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(method='ffill').fillna(method='bfill')
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    
    # 3. 시간 특성
    print("\n3. Creating time features...")
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    
    # 4. ESG 컬럼
    esg_columns = ['environment_score', 'social_score', 'governance_score', 'total_esg']
    
    # 5. 시차 특성 (더 짧은 lag 사용)
    print("\n4. Creating lag features...")
    for col in esg_columns:
        if col in df.columns:
            for lag in [1, 3, 7]:  # 30일 제거
                df[f'{col}_lag_{lag}'] = df.groupby('company_name')[col].shift(lag)
    
    # 6. 이동평균 특성 (더 짧은 window)
    print("\n5. Creating rolling features...")
    for col in esg_columns:
        if col in df.columns:
            for window in [3, 7]:  # 30일 제거
                df[f'{col}_rolling_mean_{window}'] = df.groupby('company_name')[col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).mean()
                )
    
    # 7. 결측치 재처리
    df[numeric_cols] = df[numeric_cols].fillna(method='ffill').fillna(method='bfill')
    df = df.fillna(0)
    
    # 8. 정규화
    print("\n6. Normalizing features...")
    
    normalize_columns = [
        'environment_score', 'social_score', 'governance_score', 'total_esg',
        'carbon_emissions', 'energy_consumption', 'employee_satisfaction', 'board_diversity'
    ]
    
    # Lag 및 Rolling 특성 추가
    for col in df.columns:
        if ('_lag_' in col or '_rolling_' in col) and col not in normalize_columns:
            normalize_columns.append(col)
    
    normalize_columns = [col for col in normalize_columns if col in df.columns]
    
    print(f"   Normalizing {len(normalize_columns)} features")
    
    scaler = StandardScaler()
    df[normalize_columns] = scaler.fit_transform(df[normalize_columns])
    
    # Scaler 저장
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    print("   ✓ Scaler saved")
    
    # 9. 데이터 분할 (회사별로 분할하여 충분한 validation 데이터 확보)
    print("\n7. Splitting data by company...")
    
    companies = df['company_name'].unique()
    n_companies = len(companies)
    
    # 회사를 train/val/test로 분할
    train_companies = companies[:int(n_companies * 0.7)]
    val_companies = companies[int(n_companies * 0.7):int(n_companies * 0.85)]
    test_companies = companies[int(n_companies * 0.85):]
    
    train_df = df[df['company_name'].isin(train_companies)].copy()
    val_df = df[df['company_name'].isin(val_companies)].copy()
    test_df = df[df['company_name'].isin(test_companies)].copy()
    
    print(f"   Train companies: {len(train_companies)}")
    print(f"   Val companies: {len(val_companies)}")
    print(f"   Test companies: {len(test_companies)}")
    
    # 10. 저장
    print("\n8. Saving processed data...")
    os.makedirs('data/processed', exist_ok=True)
    
    train_df.to_csv('data/processed/train_data.csv', index=False)
    val_df.to_csv('data/processed/val_data.csv', index=False)
    test_df.to_csv('data/processed/test_data.csv', index=False)
    
    print("\n" + "="*60)
    print("Preprocessing Completed!")
    print("="*60)
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"\n✓ Normalized features: {len(normalize_columns)}")
    print(f"✓ Scaler saved to: models/scaler.pkl")
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    train_df, val_df, test_df = preprocess_esg_data()
