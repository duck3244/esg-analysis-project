#!/usr/bin/env python
"""
Fixed LSTM Training Script
Solves the validation sequences = 0 issue
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import pandas as pd
import numpy as np
import yaml
from tqdm import tqdm
import os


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
        super(LSTM_ESG, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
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


def prepare_sequences(df, feature_columns, target_column, sequence_length=20):
    """시퀀스 생성 - 짧은 sequence_length 사용"""
    sequences = []
    targets = []
    
    for company in df['company_name'].unique():
        company_data = df[df['company_name'] == company].sort_values('date')
        
        # 최소 sequence_length + 1 필요
        if len(company_data) < sequence_length + 1:
            continue
            
        values = company_data[feature_columns].values
        target_values = company_data[target_column].values
        
        for i in range(len(values) - sequence_length):
            sequences.append(values[i:i+sequence_length])
            targets.append(target_values[i+sequence_length])
    
    return np.array(sequences), np.array(targets)


def train():
    print("="*60)
    print("ESG LSTM Training (Fixed)")
    print("="*60)
    
    # 설정
    try:
        with open('config/config_rtx4060.yaml', 'r') as f:
            config = yaml.safe_load(f)
    except:
        with open('config/config.yaml', 'r') as f:
            config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 데이터 로드
    print("\nLoading data...")
    train_df = pd.read_csv('data/processed/train_data.csv')
    val_df = pd.read_csv('data/processed/val_data.csv')
    
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")
    
    # Feature 선택
    feature_columns = [
        'environment_score', 'social_score', 'governance_score',
        'total_esg_lag_1', 'total_esg_lag_3', 'total_esg_lag_7'
    ]
    
    # 실제 존재하는 컬럼만
    feature_columns = [col for col in feature_columns if col in train_df.columns]
    
    if not feature_columns:
        print("Error: No valid features!")
        return
    
    target_column = 'total_esg'
    
    print(f"\nFeatures ({len(feature_columns)}):")
    for i, col in enumerate(feature_columns, 1):
        print(f"  {i}. {col}")
    
    # 시퀀스 생성 (짧은 길이 사용)
    print("\nPreparing sequences...")
    sequence_length = 20  # 60 → 20으로 감소
    
    X_train, y_train = prepare_sequences(train_df, feature_columns, target_column, sequence_length)
    X_val, y_val = prepare_sequences(val_df, feature_columns, target_column, sequence_length)
    
    print(f"Training sequences: {len(X_train)}")
    print(f"Validation sequences: {len(X_val)}")
    
    if len(X_val) == 0:
        print("\n⚠ Warning: No validation sequences!")
        print("  Please run: python preprocess.py")
        return
    
    # DataLoader
    batch_size = config['lstm']['batch_size']
    
    train_dataset = ESGDataset(X_train, y_train)
    val_dataset = ESGDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # 모델
    print("\nCreating model...")
    model = LSTM_ESG(
        input_size=len(feature_columns),
        hidden_size=128,  # 256 → 128로 감소
        num_layers=2,      # 3 → 2로 감소
        dropout=0.2
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss & Optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Mixed Precision
    use_amp = config['lstm'].get('mixed_precision', False)
    scaler = GradScaler() if use_amp else None
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)
    
    # 학습
    print("\n" + "="*60)
    print("Training Started...")
    print("="*60)
    
    epochs = config['lstm']['epochs']
    best_val_loss = float('inf')
    patience = 20
    patience_counter = 0
    
    for epoch in range(epochs):
        # Train
        model.train()
        total_train_loss = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for sequences, targets in pbar:
            sequences = sequences.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            if use_amp:
                with autocast():
                    outputs = model(sequences)
                    loss = criterion(outputs, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(sequences)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
            
            total_train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss = total_train_loss / len(train_loader)
        
        # Validation
        model.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for sequences, targets in val_loader:
                sequences = sequences.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                
                if use_amp:
                    with autocast():
                        outputs = model(sequences)
                        loss = criterion(outputs, targets)
                else:
                    outputs = model(sequences)
                    loss = criterion(outputs, targets)
                
                total_val_loss += loss.item()
        
        val_loss = total_val_loss / len(val_loader)
        
        print(f"\nEpoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Scheduler
        scheduler.step(val_loss)
        
        # Best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            os.makedirs('models', exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, 'models/lstm_esg_best.pth')
            
            print(f"  ✓ Best model saved! (Val Loss: {val_loss:.4f})")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    print("\n" + "="*60)
    print("Training Completed!")
    print("="*60)
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Model saved to: models/lstm_esg_best.pth")
    
    return model


if __name__ == "__main__":
    train()
