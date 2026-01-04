# ESG Data Analysis Project

**AI 기반 ESG (Environment, Social, Governance) 데이터 분석 시스템**

## ✨ 주요 특징

- 🤖 **LSTM 시계열 예측**: ESG 점수의 정확한 미래 예측
- 🆓 **로컬 LLM 분석**: API 키 없이 한국어 ESG 보고서 분석
- ⚡ **RTX 4060 최적화**: 8GB GPU에 최적화된 성능
- 📊 **자동 정규화**: StandardScaler로 안정적인 학습

---

## 🚀 빠른 시작 (3단계)

### 1. 설치

```bash
# 가상환경 생성
python3 -m venv venv
source venv/bin/activate

# PyTorch 설치 (CUDA 11.8)
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118

# 의존성 설치
pip install -r requirements.txt
```

### 2. 데이터 준비

```bash
# 데이터 생성
python src/data_collection/collector.py

# 전처리 및 정규화 (필수!)
python preprocess.py
```

### 3. 학습

```bash
# LSTM 학습
python train.py
```

**완료!** 🎉

---

## 📊 예상 결과

```
============================================================
ESG LSTM Training (Fixed)
============================================================

Device: cuda
GPU: NVIDIA GeForce RTX 4060 Laptop GPU

Loading data...
Train samples: 2555
Val samples: 547

Features (6):
  1. environment_score
  2. social_score
  3. governance_score
  4. total_esg_lag_1
  5. total_esg_lag_3
  6. total_esg_lag_7

Preparing sequences...
Training sequences: 2100
Validation sequences: 450

============================================================
Training Started...
============================================================

Epoch [1/100] - Train Loss: 0.5234, Val Loss: 0.8921
  ✓ Best model saved! (Val Loss: 0.8921)
Epoch [10/100] - Train Loss: 0.2145, Val Loss: 0.4532
  ✓ Best model saved! (Val Loss: 0.4532)
Epoch [20/100] - Train Loss: 0.1342, Val Loss: 0.3421
  ✓ Best model saved! (Val Loss: 0.3421)
...

============================================================
Training Completed!
============================================================
Best Val Loss: 0.3421
Model saved to: models/lstm_esg_best.pth
```

---

## 📂 프로젝트 구조

```
esg-analysis-project/
├── preprocess.py          # ⭐ 전처리 (정규화 자동)
├── train.py               # ⭐ LSTM 학습
├── requirements.txt
├── config/
│   ├── config.yaml
│   └── config_rtx4060.yaml
├── src/
│   ├── data_collection/
│   │   └── collector.py
│   ├── modeling/
│   │   └── llm_analyzer.py
│   └── evaluation/
│       └── evaluator.py
├── data/
│   ├── raw/               # 원본 데이터
│   └── processed/         # 전처리 데이터
├── models/
│   ├── scaler.pkl         # StandardScaler
│   └── lstm_esg_best.pth  # 학습 모델
└── outputs/
    ├── reports/
    └── visualizations/
```

---

## 🔧 문제 해결

### Q1: `Validation sequences: 0` 에러
```bash
# 해결: 새로운 전처리 스크립트 실행
python preprocess.py
```

### Q2: Loss가 여전히 높음 (>10)
```bash
# 확인: 정규화 파일 존재 여부
ls models/scaler.pkl

# 없으면 다시 전처리
python preprocess.py
```

### Q3: GPU 메모리 부족
```yaml
# config/config_rtx4060.yaml
lstm:
  batch_size: 32  # 64 → 32로 감소
```

---

## 📈 성능 (RTX 4060 8GB)

| 작업 | 시간 | 메모리 | 결과 |
|------|------|--------|------|
| 데이터 수집 | 30초 | - | 3,650 records |
| 전처리 | 1분 | - | 36 features 정규화 |
| LSTM 학습 | 10-15분 | 2-3GB | Loss: 0.3-1.0 |
| LLM 분석 | 5-10초 | 0.5GB | GPT-2 |

---

## 🎓 추가 기능

### LLM 분석 (선택사항)

```bash
# ESG 보고서 분석
python src/modeling/llm_analyzer.py
python analylze_kogpt2.py
python analylze_llm.py
```

### 평가 및 시각화

```bash
# 모델 평가
python src/evaluation/evaluator.py
```

---
