"""
ESG Evaluation and Reporting Module
Evaluates model performance and generates comprehensive ESG reports.
"""

import sys
import os
# 프로젝트 루트를 Python path에 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import pandas as pd
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import json
from datetime import datetime


class ESGEvaluator:
    """ESG 모델 평가 및 리포팅 클래스"""
    
    def __init__(self, output_path: str = "outputs"):
        self.output_path = output_path
        self.reports_path = os.path.join(output_path, "reports")
        self.viz_path = os.path.join(output_path, "visualizations")
        
        os.makedirs(self.reports_path, exist_ok=True)
        os.makedirs(self.viz_path, exist_ok=True)
        
    def evaluate_lstm_model(self, model, test_loader, device) -> Dict:
        """LSTM 모델 평가"""
        model.eval()
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for sequences, targets in test_loader:
                sequences = sequences.to(device)
                targets = targets.to(device)
                
                outputs = model(sequences)
                
                predictions.extend(outputs.cpu().numpy())
                actuals.extend(targets.cpu().numpy())
        
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        # 평가 메트릭 계산
        # MAPE: 표준화(평균≈0) 데이터에서 div-by-zero 방지를 위해 |actual| > 1e-6 마스킹
        mape_mask = np.abs(actuals) > 1e-6
        mape = (
            np.mean(np.abs((actuals[mape_mask] - predictions[mape_mask]) / actuals[mape_mask])) * 100
            if mape_mask.any() else float('nan')
        )
        metrics = {
            'mse': mean_squared_error(actuals, predictions),
            'rmse': np.sqrt(mean_squared_error(actuals, predictions)),
            'mae': mean_absolute_error(actuals, predictions),
            'r2': r2_score(actuals, predictions),
            'mape': mape
        }
        
        return metrics, predictions, actuals
    
    def plot_predictions(self, actuals: np.ndarray, 
                        predictions: np.ndarray,
                        title: str = "ESG Score Predictions",
                        save_name: str = "predictions.png"):
        """예측 결과 시각화"""
        plt.figure(figsize=(12, 6))
        
        # 실제값 vs 예측값 산점도
        plt.subplot(1, 2, 1)
        plt.scatter(actuals, predictions, alpha=0.5)
        plt.plot([actuals.min(), actuals.max()], 
                [actuals.min(), actuals.max()], 'r--', lw=2)
        plt.xlabel('Actual ESG Score')
        plt.ylabel('Predicted ESG Score')
        plt.title('Actual vs Predicted')
        plt.grid(True, alpha=0.3)
        
        # 시계열 플롯
        plt.subplot(1, 2, 2)
        plt.plot(actuals[:100], label='Actual', marker='o', markersize=3)
        plt.plot(predictions[:100], label='Predicted', marker='x', markersize=3)
        plt.xlabel('Sample Index')
        plt.ylabel('ESG Score')
        plt.title('Time Series Comparison (First 100 samples)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.viz_path, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Prediction plot saved to {save_path}")
    
    def plot_error_distribution(self, actuals: np.ndarray,
                                predictions: np.ndarray,
                                save_name: str = "error_distribution.png"):
        """오차 분포 시각화"""
        errors = predictions - actuals
        
        plt.figure(figsize=(12, 5))
        
        # 오차 히스토그램
        plt.subplot(1, 2, 1)
        plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
        plt.xlabel('Prediction Error')
        plt.ylabel('Frequency')
        plt.title('Error Distribution')
        plt.axvline(x=0, color='r', linestyle='--', linewidth=2)
        plt.grid(True, alpha=0.3)
        
        # 오차의 시계열 플롯
        plt.subplot(1, 2, 2)
        plt.plot(errors, alpha=0.6)
        plt.xlabel('Sample Index')
        plt.ylabel('Prediction Error')
        plt.title('Prediction Errors Over Time')
        plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.viz_path, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Error distribution plot saved to {save_path}")
    
    def plot_esg_trends(self, df: pd.DataFrame, 
                       companies: List[str] = None,
                       save_name: str = "esg_trends.png"):
        """ESG 점수 트렌드 시각화"""
        if companies is None:
            companies = df['company_name'].unique()[:5]  # 상위 5개 회사
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Environment Score Trend
        ax = axes[0, 0]
        for company in companies:
            company_data = df[df['company_name'] == company].sort_values('date')
            ax.plot(company_data['date'], company_data['environment_score'], 
                   label=company, marker='o', markersize=2)
        ax.set_xlabel('Date')
        ax.set_ylabel('Score')
        ax.set_title('Environment Score Trend')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Social Score Trend
        ax = axes[0, 1]
        for company in companies:
            company_data = df[df['company_name'] == company].sort_values('date')
            ax.plot(company_data['date'], company_data['social_score'], 
                   label=company, marker='o', markersize=2)
        ax.set_xlabel('Date')
        ax.set_ylabel('Score')
        ax.set_title('Social Score Trend')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Governance Score Trend
        ax = axes[1, 0]
        for company in companies:
            company_data = df[df['company_name'] == company].sort_values('date')
            ax.plot(company_data['date'], company_data['governance_score'], 
                   label=company, marker='o', markersize=2)
        ax.set_xlabel('Date')
        ax.set_ylabel('Score')
        ax.set_title('Governance Score Trend')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Total ESG Score Trend
        ax = axes[1, 1]
        for company in companies:
            company_data = df[df['company_name'] == company].sort_values('date')
            ax.plot(company_data['date'], company_data['total_esg'], 
                   label=company, marker='o', markersize=2)
        ax.set_xlabel('Date')
        ax.set_ylabel('Score')
        ax.set_title('Total ESG Score Trend')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.viz_path, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"ESG trends plot saved to {save_path}")
    
    def plot_esg_comparison(self, df: pd.DataFrame,
                           save_name: str = "esg_comparison.png"):
        """기업별 ESG 점수 비교"""
        # 최신 데이터만 사용
        latest_data = df.sort_values('date').groupby('company_name').last().reset_index()
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 막대 그래프
        ax = axes[0]
        x = np.arange(len(latest_data))
        width = 0.2
        
        ax.bar(x - width*1.5, latest_data['environment_score'], 
               width, label='Environment', alpha=0.8)
        ax.bar(x - width*0.5, latest_data['social_score'], 
               width, label='Social', alpha=0.8)
        ax.bar(x + width*0.5, latest_data['governance_score'], 
               width, label='Governance', alpha=0.8)
        ax.bar(x + width*1.5, latest_data['total_esg'], 
               width, label='Total ESG', alpha=0.8)
        
        ax.set_xlabel('Company')
        ax.set_ylabel('Score')
        ax.set_title('ESG Scores by Company')
        ax.set_xticks(x)
        ax.set_xticklabels(latest_data['company_name'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # 히트맵
        ax = axes[1]
        heatmap_data = latest_data[['environment_score', 'social_score', 
                                     'governance_score', 'total_esg']].T
        heatmap_data.columns = latest_data['company_name']
        
        sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='YlGnBu', 
                   ax=ax, cbar_kws={'label': 'Score'})
        ax.set_title('ESG Scores Heatmap')
        ax.set_ylabel('ESG Category')
        
        plt.tight_layout()
        save_path = os.path.join(self.viz_path, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"ESG comparison plot saved to {save_path}")
    
    def generate_evaluation_report(self, metrics: Dict, 
                                   llm_analyses: List[Dict] = None) -> str:
        """종합 평가 리포트 생성"""
        report = f"""
# ESG Analysis Evaluation Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 1. LSTM Model Performance

### Regression Metrics
- Mean Squared Error (MSE): {metrics['mse']:.4f}
- Root Mean Squared Error (RMSE): {metrics['rmse']:.4f}
- Mean Absolute Error (MAE): {metrics['mae']:.4f}
- R² Score: {metrics['r2']:.4f}
- Mean Absolute Percentage Error (MAPE): {metrics['mape']:.2f}%

### Model Interpretation
"""
        if metrics['r2'] > 0.8:
            report += "- 모델은 ESG 점수를 매우 잘 예측하고 있습니다.\n"
        elif metrics['r2'] > 0.6:
            report += "- 모델은 ESG 점수를 적절히 예측하고 있습니다.\n"
        else:
            report += "- 모델 성능 개선이 필요합니다.\n"
        
        report += f"\n## 2. Prediction Accuracy\n"
        report += f"- 평균적으로 예측값은 실제값과 ±{metrics['mae']:.2f} 점 차이가 납니다.\n"
        report += f"- 예측 오차율은 약 {metrics['mape']:.2f}%입니다.\n"
        
        if llm_analyses:
            report += f"\n## 3. LLM-based Qualitative Analysis\n"
            report += f"- 총 {len(llm_analyses)}개 기업의 ESG 보고서를 분석했습니다.\n"
            
            avg_env = np.mean([a.get('environmental', {}).get('score', 0) 
                              for a in llm_analyses if a])
            avg_social = np.mean([a.get('social', {}).get('score', 0) 
                                 for a in llm_analyses if a])
            avg_gov = np.mean([a.get('governance', {}).get('score', 0) 
                              for a in llm_analyses if a])
            
            report += f"\n### 평균 점수\n"
            report += f"- Environment: {avg_env:.1f}/100\n"
            report += f"- Social: {avg_social:.1f}/100\n"
            report += f"- Governance: {avg_gov:.1f}/100\n"
        
        report += f"\n## 4. Recommendations\n"
        report += "- LSTM 모델을 통한 정량적 예측과 LLM 분석을 통한 정성적 평가를 결합하여 종합적인 ESG 평가 시스템을 구축했습니다.\n"
        report += "- 지속적인 데이터 수집과 모델 업데이트가 필요합니다.\n"
        report += "- 추가적인 외부 요인(경제 지표, 정책 변화 등)을 고려하면 예측 정확도를 더 높일 수 있습니다.\n"
        
        return report
    
    def save_report(self, report_text: str, 
                   filename: str = "evaluation_report.md"):
        """리포트 저장"""
        filepath = os.path.join(self.reports_path, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"Report saved to {filepath}")


def _e2e_evaluate():
    """End-to-end: load model, scaler, test data; report metrics on real ESG scale.

    Standardized metrics (model space) and original-scale metrics are both reported.
    """
    import joblib
    from torch.utils.data import DataLoader

    # train.py exports LSTM_ESG / ESGDataset / prepare_sequences
    from train import ESGDataset, LSTM_ESG, prepare_sequences

    model_path = "models/lstm_esg_best.pth"
    test_path = "data/processed/test_data.csv"
    scaler_path = "models/scaler.pkl"
    cols_path = "models/scaler_columns.pkl"

    for p in (model_path, test_path, scaler_path):
        if not os.path.exists(p):
            print(f"Missing: {p}")
            print("Run `python preprocess.py` then `python train.py` first.")
            return

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    feature_columns = ckpt["feature_columns"]
    target_column = ckpt["target_column"]
    sequence_length = ckpt["sequence_length"]
    mcfg = ckpt["model_config"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTM_ESG(**mcfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_df = pd.read_csv(test_path)
    if len(test_df) == 0:
        print("Test set is empty. Check preprocess split_strategy/ratios.")
        return

    X_test, y_test = prepare_sequences(test_df, feature_columns, target_column, sequence_length)
    if len(X_test) == 0:
        print(f"No test sequences (sequence_length={sequence_length} exceeds per-company length).")
        return
    test_loader = DataLoader(ESGDataset(X_test, y_test), batch_size=64, shuffle=False)

    evaluator = ESGEvaluator()
    metrics_std, preds_std, actuals_std = evaluator.evaluate_lstm_model(model, test_loader, device)

    # Inverse-transform back to original ESG scale using saved scaler + column list
    scaler = joblib.load(scaler_path)
    inverse_metrics = None
    if os.path.exists(cols_path):
        norm_cols = joblib.load(cols_path)
        if target_column in norm_cols:
            idx = norm_cols.index(target_column)
            mean = scaler.mean_[idx]
            std = scaler.scale_[idx]
            preds_orig = preds_std * std + mean
            actuals_orig = actuals_std * std + mean

            mape_mask = np.abs(actuals_orig) > 1e-6
            mape_o = (
                np.mean(np.abs((actuals_orig[mape_mask] - preds_orig[mape_mask]) / actuals_orig[mape_mask])) * 100
                if mape_mask.any() else float("nan")
            )
            inverse_metrics = {
                "mse": mean_squared_error(actuals_orig, preds_orig),
                "rmse": float(np.sqrt(mean_squared_error(actuals_orig, preds_orig))),
                "mae": mean_absolute_error(actuals_orig, preds_orig),
                "r2": r2_score(actuals_orig, preds_orig),
                "mape": float(mape_o),
            }

            evaluator.plot_predictions(actuals_orig, preds_orig, save_name="predictions.png")
            evaluator.plot_error_distribution(actuals_orig, preds_orig, save_name="error_distribution.png")

    print("\n" + "=" * 60)
    print("Standardized-space metrics (model output scale):")
    for k, v in metrics_std.items():
        print(f"  {k:>5} = {v:.4f}")

    if inverse_metrics:
        print("\nOriginal-scale metrics (ESG score):")
        for k, v in inverse_metrics.items():
            print(f"  {k:>5} = {v:.4f}")
        report_metrics = inverse_metrics
    else:
        print("\n(scaler_columns.pkl missing — only standardized metrics available)")
        report_metrics = metrics_std

    report = evaluator.generate_evaluation_report(report_metrics)
    evaluator.save_report(report)
    print("\nEvaluation completed.")


if __name__ == "__main__":
    _e2e_evaluate()
