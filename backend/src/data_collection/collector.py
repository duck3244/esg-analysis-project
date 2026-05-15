"""
ESG Data Collection Module
Collects ESG data from various sources including APIs, web scraping, and databases.
"""

import pandas as pd
import requests
from datetime import datetime, timedelta
import yfinance as yf
from typing import List, Dict
import os


class ESGDataCollector:
    """ESG 데이터 수집을 위한 클래스"""
    
    def __init__(self, output_path: str = "data/raw"):
        self.output_path = output_path
        os.makedirs(output_path, exist_ok=True)
        
    def collect_stock_esg_data(self, tickers: List[str], 
                                start_date: str, 
                                end_date: str) -> pd.DataFrame:
        """
        주식 티커를 기반으로 ESG 데이터 수집
        
        Args:
            tickers: 주식 티커 리스트
            start_date: 시작 날짜 (YYYY-MM-DD)
            end_date: 종료 날짜 (YYYY-MM-DD)
            
        Returns:
            DataFrame: ESG 데이터
        """
        all_data = []
        
        for ticker in tickers:
            try:
                stock = yf.Ticker(ticker)
                
                # ESG 점수 수집 (yfinance에서 제공하는 경우)
                esg_data = {
                    'ticker': ticker,
                    'date': datetime.now().strftime('%Y-%m-%d'),
                    'company_name': stock.info.get('longName', ticker)
                }
                
                # ESG 관련 정보가 있다면 추가
                # yfinance.Ticker.sustainability 는 DataFrame(혹은 None)을 반환하고
                # 메트릭명을 index로 갖는다. (이전 코드의 dict-style .get()은 항상 실패)
                sustainability = getattr(stock, 'sustainability', None)
                if isinstance(sustainability, pd.DataFrame) and not sustainability.empty:
                    try:
                        s = sustainability.iloc[:, 0]
                        esg_data.update({
                            'environment_score': s.get('environmentScore'),
                            'social_score': s.get('socialScore'),
                            'governance_score': s.get('governanceScore'),
                            'total_esg': s.get('totalEsg'),
                        })
                    except Exception as parse_err:
                        print(f"  Warning: failed to parse sustainability for {ticker}: {parse_err}")
                
                all_data.append(esg_data)
                
            except Exception as e:
                print(f"Error collecting data for {ticker}: {str(e)}")
                
        df = pd.DataFrame(all_data)
        return df
    
    def collect_company_reports(self, company_urls: Dict[str, str]) -> Dict:
        """
        기업 ESG 보고서 URL에서 데이터 수집
        
        Args:
            company_urls: {company_name: report_url} 형태의 딕셔너리
            
        Returns:
            Dict: 수집된 보고서 데이터
        """
        reports = {}
        
        for company, url in company_urls.items():
            try:
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    reports[company] = {
                        'url': url,
                        'content': response.text,
                        'collected_at': datetime.now().isoformat()
                    }
            except Exception as e:
                print(f"Error collecting report for {company}: {str(e)}")
                
        return reports
    
    def generate_synthetic_data(self, num_companies: int = 10, 
                                 num_periods: int = 100) -> pd.DataFrame:
        """
        테스트용 합성 ESG 데이터 생성
        
        Args:
            num_companies: 생성할 회사 수
            num_periods: 시계열 기간 수
            
        Returns:
            DataFrame: 합성 ESG 데이터
        """
        import numpy as np
        
        data = []
        
        for company_id in range(num_companies):
            company_name = f"Company_{company_id+1}"
            
            # 초기 ESG 점수 설정
            base_env = np.random.uniform(50, 80)
            base_social = np.random.uniform(50, 80)
            base_gov = np.random.uniform(50, 80)
            
            for period in range(num_periods):
                date = datetime.now() - timedelta(days=num_periods - period)
                
                # 시간에 따른 변동 추가
                env_score = base_env + np.random.normal(0, 5) + period * 0.1
                social_score = base_social + np.random.normal(0, 5) + period * 0.08
                gov_score = base_gov + np.random.normal(0, 5) + period * 0.05
                
                # 추가 메트릭
                data.append({
                    'company_name': company_name,
                    'date': date.strftime('%Y-%m-%d'),
                    'environment_score': max(0, min(100, env_score)),
                    'social_score': max(0, min(100, social_score)),
                    'governance_score': max(0, min(100, gov_score)),
                    'carbon_emissions': np.random.uniform(1000, 5000),
                    'energy_consumption': np.random.uniform(500, 2000),
                    'employee_satisfaction': np.random.uniform(60, 95),
                    'board_diversity': np.random.uniform(20, 60),
                    'total_esg': (env_score + social_score + gov_score) / 3
                })
        
        df = pd.DataFrame(data)
        return df
    
    def save_data(self, df: pd.DataFrame, filename: str):
        """데이터를 CSV 파일로 저장"""
        filepath = os.path.join(self.output_path, filename)
        df.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")


if __name__ == "__main__":
    # 데이터 수집 실행 예제
    collector = ESGDataCollector()
    
    # 합성 데이터 생성 및 저장
    print("Generating synthetic ESG data...")
    synthetic_data = collector.generate_synthetic_data(num_companies=10, num_periods=365)
    collector.save_data(synthetic_data, "esg_timeseries.csv")
    
    print("Data collection completed!")
