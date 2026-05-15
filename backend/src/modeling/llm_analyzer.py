"""
LLM-based ESG Analysis Module
Analyzes ESG reports using Local Hugging Face Models (API key not required!)
Fallback to OpenAI/Anthropic API if needed
"""

import sys
import os
# 프로젝트 루트를 Python path에 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import json
import yaml
from typing import Dict, List, Optional
import pandas as pd
from datetime import datetime

# 로컬 LLM 사용 (API 키 불필요)
try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    LOCAL_LLM_AVAILABLE = True
except ImportError:
    LOCAL_LLM_AVAILABLE = False
    print("Warning: transformers not installed. Install with: pip install transformers")


class LLMESGAnalyzer:
    """LLM을 활용한 ESG 텍스트 분석 클래스 (로컬 모델 우선).

    Scoring strategy:
      1. Try LLM-generated "N점" patterns first (3 numbers).
      2. Fall back to keyword baseline from the report text itself —
         the previous behavior of returning hardcoded 75 was misleading.
    """

    _ENV_KEYWORDS = [
        '탄소', 'carbon', '배출', 'emission', '재생', 'renewable',
        '환경', 'environment', '에너지', 'energy',
    ]
    _SOCIAL_KEYWORDS = [
        '직원', 'employee', '만족', 'satisfaction', '다양', 'diversity',
        '사회', 'social', '복지', 'welfare', '안전', 'safety',
    ]
    _GOV_KEYWORDS = [
        '이사회', 'board', '지배구조', 'governance', '윤리', 'ethics',
        '투명', 'transparent', '컴플라이언스', 'compliance',
    ]

    @staticmethod
    def _keyword_score(text_lower: str, keywords: list) -> int:
        import re as _re
        score = 50
        for kw in keywords:
            if kw in text_lower:
                score += 8
        if _re.search(r'\d+%', text_lower):
            score += 10
        return min(100, score)

    def __init__(self, config_path: str = "config/config.yaml", use_local: bool = True):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.use_local = use_local and LOCAL_LLM_AVAILABLE
        
        if self.use_local:
            print("Using Local Hugging Face Model (No API key required)")
            self.model_name = "skt/kogpt2-base-v2"  # 한국어 ESG 보고서 분석에 적합
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self._load_local_model()
        else:
            print("Using API-based LLM")
            self.api_key = os.getenv('OPENAI_API_KEY') or os.getenv('ANTHROPIC_API_KEY')
            self.model_name = self.config['llm'].get('model_name', 'gpt-3.5-turbo')
    
    def _load_local_model(self):
        """로컬 모델 로드"""
        try:
            print(f"Loading model: {self.model_name}")
            print(f"Device: {self.device}")
            
            # KoGPT2를 위한 특수 토큰 설정
            if "kogpt2" in self.model_name.lower():
                print("Loading KoGPT2 tokenizer...")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    bos_token='</s>',
                    eos_token='</s>',
                    unk_token='<unk>',
                    pad_token='<pad>',
                    mask_token='<mask>'
                )
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=True
                )
                # Pad token 설정
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
            
            print("Loading model...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
            
            self.model.eval()
            print("✓ Model loaded successfully!")
            
            if torch.cuda.is_available():
                print(f"GPU Memory: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
            
        except Exception as e:
            print(f"Error loading local model: {str(e)}")
            import traceback
            traceback.print_exc()
            print("\nFalling back to API mode...")
            self.use_local = False
            # API 모드로 전환 시 api_key 초기화
            self.api_key = os.getenv('OPENAI_API_KEY') or os.getenv('ANTHROPIC_API_KEY')
        
    def _generate_local(self, prompt: str, max_length: int = 1024) -> str:
        """로컬 모델로 응답 생성"""
        try:
            # 모델이 실제로 로드된 디바이스로 입력 전송 (mismatch 방지)
            device = next(self.model.parameters()).device

            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=100,  # 더 짧게
                    temperature=0.8,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )

            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # 프롬프트 제거
            if prompt in response:
                response = response.replace(prompt, "").strip()

            return response

        except Exception as e:
            print(f"Error in local generation: {str(e)}")
            return ""

    def create_esg_analysis_prompt(self, report_text: str) -> str:
        """ESG 분석을 위한 프롬프트 생성"""
        prompt = f"""
다음은 기업의 ESG 보고서 텍스트입니다. 이 보고서를 분석하여 다음 항목에 대한 평가를 제공해주세요:

1. 환경(Environmental) 측면:
   - 탄소 배출 및 기후 변화 대응
   - 에너지 효율성 및 재생에너지 사용
   - 폐기물 관리 및 순환경제
   - 물 자원 관리
   - 생물다양성 보호

2. 사회(Social) 측면:
   - 직원 복지 및 근무 환경
   - 다양성 및 포용성
   - 지역사회 기여
   - 인권 및 노동 관행
   - 제품 안전성 및 고객 만족

3. 지배구조(Governance) 측면:
   - 이사회 구성 및 독립성
   - 임원 보상 체계
   - 주주 권리
   - 비즈니스 윤리 및 컴플라이언스
   - 리스크 관리

각 항목에 대해 다음과 같이 평가해주세요:
- 점수: 0-100 (높을수록 우수)
- 주요 발견사항
- 개선이 필요한 영역
- 긍정적인 관행

보고서 텍스트:
{report_text}

JSON 형식으로 응답해주세요.
"""
        return prompt

    def analyze_with_openai(self, prompt: str) -> Dict:
        """OpenAI API를 사용한 분석"""
        try:
            import openai
            openai.api_key = self.api_key

            response = openai.ChatCompletion.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "당신은 ESG 전문 분석가입니다."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config['llm']['temperature'],
                max_tokens=self.config['llm']['max_tokens']
            )

            result = response.choices[0].message.content
            return json.loads(result)

        except Exception as e:
            print(f"Error in OpenAI API call: {str(e)}")
            return None

    def analyze_with_anthropic(self, prompt: str) -> Dict:
        """Anthropic API를 사용한 분석"""
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=self.api_key)

            message = client.messages.create(
                model="claude-3-opus-20240229",
                max_tokens=self.config['llm']['max_tokens'],
                temperature=self.config['llm']['temperature'],
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            result = message.content[0].text
            return json.loads(result)

        except Exception as e:
            print(f"Error in Anthropic API call: {str(e)}")
            return None

    def analyze_report(self, report_text: str,
                      company_name: str,
                      use_anthropic: bool = False) -> Dict:
        """ESG 보고서 분석 (로컬 모델 우선)"""
        print(f"Analyzing ESG report for {company_name}...")

        prompt = self.create_esg_analysis_prompt(report_text)

        result = None

        # 로컬 모델 사용
        if self.use_local:
            print("Using local Hugging Face model...")
            response = self._generate_local(prompt)

            # 보고서 텍스트 기반 키워드 점수 (LLM 출력이 깨져도 안정적)
            text_lower = report_text.lower()
            env_score = self._keyword_score(text_lower, self._ENV_KEYWORDS)
            social_score = self._keyword_score(text_lower, self._SOCIAL_KEYWORDS)
            gov_score = self._keyword_score(text_lower, self._GOV_KEYWORDS)

            # 응답에 명시적 "N점" 패턴이 3개 이상 있으면 우선 사용
            import re as _re
            numbers = _re.findall(r"(\d+)\s*점", response or "")
            if len(numbers) >= 3:
                try:
                    env_score = min(100, max(0, int(numbers[0])))
                    social_score = min(100, max(0, int(numbers[1])))
                    gov_score = min(100, max(0, int(numbers[2])))
                except ValueError:
                    pass

            result = {
                'company_name': company_name,
                'analyzed_at': datetime.now().isoformat(),
                'model_used': self.model_name,
                'environment': {'score': env_score},
                'social': {'score': social_score},
                'governance': {'score': gov_score},
                'total_esg': (env_score + social_score + gov_score) / 3,
                'analysis': response or "(empty LLM response — scores from keyword baseline)"
            }

        # API 사용 (fallback) - api_key 확인
        if not result:
            if not hasattr(self, 'api_key') or not self.api_key:
                print("\n⚠ Local model failed and no API key available.")
                print("  Please use: python analyze_kogpt2.py")
                return {
                    'company_name': company_name,
                    'analyzed_at': datetime.now().isoformat(),
                    'error': 'Local model failed and no API key',
                    'environment': {'score': 0},
                    'social': {'score': 0},
                    'governance': {'score': 0},
                    'total_esg': 0,
                    'analysis': 'Analysis failed. Use analyze_kogpt2.py instead.'
                }

            if use_anthropic:
                result = self.analyze_with_anthropic(prompt)
            else:
                result = self.analyze_with_openai(prompt)

        if result:
            result['company_name'] = company_name
            result['analyzed_at'] = datetime.now().isoformat()

        return result

    def generate_esg_summary(self, analysis_results: List[Dict]) -> str:
        """여러 분석 결과를 요약"""
        summary_prompt = f"""
다음은 여러 기업의 ESG 분석 결과입니다. 이를 종합하여 다음 내용을 포함한 요약 보고서를 작성해주세요:

1. 전체적인 ESG 트렌드
2. 업계 평균 점수
3. 우수 사례 기업
4. 공통적인 개선 필요 영역
5. 향후 권장사항

분석 결과:
{json.dumps(analysis_results, indent=2, ensure_ascii=False)}
"""

        # LLM API 호출
        try:
            import openai
            openai.api_key = self.api_key

            response = openai.ChatCompletion.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "당신은 ESG 전문 분석가입니다."},
                    {"role": "user", "content": summary_prompt}
                ],
                temperature=0.3,
                max_tokens=2000
            )

            return response.choices[0].message.content

        except Exception as e:
            print(f"Error generating summary: {str(e)}")
            return None

    def extract_key_metrics(self, report_text: str) -> Dict:
        """보고서에서 주요 ESG 메트릭 추출"""
        extraction_prompt = f"""
다음 ESG 보고서에서 정량적 메트릭을 추출해주세요:

- 탄소 배출량 (톤 CO2e)
- 재생에너지 사용 비율 (%)
- 물 사용량
- 폐기물 재활용률 (%)
- 여성 임직원 비율 (%)
- 이사회 다양성 지표
- 안전사고 발생률
- 직원 만족도 점수

보고서:
{report_text}

JSON 형식으로 추출된 메트릭과 그 값을 제공해주세요.
"""

        try:
            import openai
            openai.api_key = self.api_key

            response = openai.ChatCompletion.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "당신은 데이터 추출 전문가입니다."},
                    {"role": "user", "content": extraction_prompt}
                ],
                temperature=0.1,
                max_tokens=1000
            )

            result = response.choices[0].message.content
            return json.loads(result)

        except Exception as e:
            print(f"Error extracting metrics: {str(e)}")
            return None

    def save_analysis(self, analysis: Dict, output_path: str = "outputs/reports"):
        """분석 결과 저장"""
        os.makedirs(output_path, exist_ok=True)

        company_name = analysis.get('company_name', 'unknown')
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{company_name}_{timestamp}_analysis.json"

        filepath = os.path.join(output_path, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)

        print(f"Analysis saved to {filepath}")


if __name__ == "__main__":
    print("="*60)
    print("ESG LLM Analyzer - Local Model (No API key needed!)")
    print("="*60)

    # LLM 분석 실행 예제
    analyzer = LLMESGAnalyzer(use_local=True)

    # 샘플 보고서 텍스트
    sample_reports = {
        "삼성전자": """
        우리 회사는 2024년에 탄소 배출량을 전년 대비 15% 감소시켰으며,
        재생에너지 사용 비율을 35%로 확대했습니다. 
        직원 만족도는 85점을 기록했으며, 여성 임원 비율은 30%에 달합니다.
        지역사회 공헌 활동으로 100억원을 투자했습니다.
        이사회 독립성을 강화하고 투명한 의사결정 구조를 구축했습니다.
        """,

        "현대자동차": """
        전기차 생산을 통해 탄소 중립에 기여하고 있으며,
        안전한 근무 환경 조성으로 산업재해율을 0.5%로 낮췄습니다.
        다양성 증진을 위해 여성 관리자 비율을 25%로 확대했습니다.
        윤리경영 강화와 리스크 관리 시스템을 도입했습니다.
        """
    }

    # 분석 수행
    for company, report in sample_reports.items():
        print(f"\n{'='*60}")
        print(f"Analyzing: {company}")
        print('='*60)

        result = analyzer.analyze_report(report, company)

        if result:
            print(f"\n✓ Analysis completed!")
            print(f"Environment Score: {result.get('environment', {}).get('score', 'N/A')}")
            print(f"Social Score: {result.get('social', {}).get('score', 'N/A')}")
            print(f"Governance Score: {result.get('governance', {}).get('score', 'N/A')}")
            print(f"Total ESG: {result.get('total_esg', 'N/A')}")

            # 첫 번째 결과만 저장
            if company == list(sample_reports.keys())[0]:
                analyzer.save_analysis(result)
        else:
            print("Analysis failed.")

    print("\n" + "="*60)
    print("All analyses completed!")
    print("="*60)