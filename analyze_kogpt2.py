#!/usr/bin/env python
"""
KoGPT2 ESG Analyzer
한국어 특화 GPT-2 모델로 ESG 분석
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import re
from datetime import datetime


class KoGPT2ESGAnalyzer:
    """KoGPT2 기반 ESG 분석기"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Device: {self.device}")
        print("\nLoading KoGPT2 model...")
        
        try:
            # KoGPT2 토크나이저 로드
            self.tokenizer = AutoTokenizer.from_pretrained(
                "skt/kogpt2-base-v2",
                bos_token='</s>',
                eos_token='</s>',
                unk_token='<unk>',
                pad_token='<pad>',
                mask_token='<mask>'
            )
            
            print("Tokenizer loaded!")
            print(f"  Vocab size: {len(self.tokenizer)}")
            print(f"  PAD token: {self.tokenizer.pad_token}")
            
            # KoGPT2 모델 로드
            self.model = AutoModelForCausalLM.from_pretrained(
                "skt/kogpt2-base-v2",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                low_cpu_mem_usage=True
            )
            
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print("✓ Model loaded successfully!")
            
            if torch.cuda.is_available():
                print(f"GPU Memory: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
                
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def analyze(self, company: str, report_text: str) -> dict:
        """ESG 분석"""
        
        print(f"\nAnalyzing: {company}")
        
        # 한국어 프롬프트
        prompt = f"""다음은 {company}의 ESG 보고서입니다.

보고서: {report_text}

환경(E), 사회(S), 지배구조(G)를 각각 100점 만점으로 평가하세요.

평가:
환경(E):"""
        
        try:
            # 토크나이즈
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            # 생성
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=150,
                    temperature=0.8,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.2
                )
            
            # 디코딩
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 프롬프트 제거
            if prompt in response:
                response = response.replace(prompt, "").strip()
            
            print(f"Generated response: {response[:200]}...")
            
            # 점수 추출 (정규표현식 + 키워드)
            text_lower = report_text.lower()
            
            # 기본 점수 (키워드 기반)
            env_score = self._calculate_score(text_lower, [
                '탄소', 'carbon', '배출', 'emission', '재생', 'renewable', 
                '환경', 'environment', '에너지', 'energy'
            ])
            
            social_score = self._calculate_score(text_lower, [
                '직원', 'employee', '만족', 'satisfaction', '다양', 'diversity',
                '사회', 'social', '복지', 'welfare', '안전', 'safety'
            ])
            
            gov_score = self._calculate_score(text_lower, [
                '이사회', 'board', '지배구조', 'governance', '윤리', 'ethics',
                '투명', 'transparent', '컴플라이언스', 'compliance'
            ])
            
            # 생성된 응답에서 숫자 추출 시도
            numbers = re.findall(r'(\d+)점', response)
            if len(numbers) >= 3:
                try:
                    env_score = min(100, max(0, int(numbers[0])))
                    social_score = min(100, max(0, int(numbers[1])))
                    gov_score = min(100, max(0, int(numbers[2])))
                except:
                    pass
            
            total_esg = (env_score + social_score + gov_score) / 3
            
            # 결과 구성
            analysis = f"""
ESG 분석 결과 ({company}):

환경(E): {env_score}점
- 탄소 배출 및 에너지 효율성
- 재생에너지 사용 및 환경 보호

사회(S): {social_score}점  
- 직원 복지 및 만족도
- 다양성 및 사회적 책임

지배구조(G): {gov_score}점
- 이사회 구성 및 독립성
- 윤리경영 및 투명성

총점: {total_esg:.1f}점

AI 생성 평가:
{response[:300]}
"""
            
            result = {
                'company': company,
                'environment_score': env_score,
                'social_score': social_score,
                'governance_score': gov_score,
                'total_esg': total_esg,
                'analysis': analysis.strip(),
                'ai_response': response,
                'timestamp': datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            print(f"Error during analysis: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def _calculate_score(self, text: str, keywords: list) -> int:
        """키워드 기반 점수 계산"""
        score = 50  # 기본 점수
        
        for keyword in keywords:
            if keyword in text:
                score += 8
        
        # 숫자 발견 시 보너스
        numbers = re.findall(r'\d+%', text)
        if numbers:
            score += 10
        
        return min(100, score)


def main():
    print("="*60)
    print("KoGPT2 ESG Analyzer")
    print("="*60)
    
    try:
        # 분석기 초기화
        analyzer = KoGPT2ESGAnalyzer()
        
        # 샘플 데이터
        reports = {
            "삼성전자": """
            2024년 삼성전자는 탄소 배출량을 15% 감소시켰으며,
            재생에너지 사용 비율을 40%로 확대했습니다.
            직원 만족도는 88점을 기록했으며,
            여성 임원 비율을 30%로 높였습니다.
            이사회의 독립성을 강화하고 투명한 의사결정 구조를 구축했습니다.
            """,
            
            "현대자동차": """
            현대자동차는 전기차 생산을 50% 증가시켜 탄소 중립에 기여하고 있습니다.
            안전한 근무 환경 조성으로 산업재해율을 0.5%로 낮췄습니다.
            다양성 증진을 위해 여성 관리자 비율을 25%로 확대했습니다.
            윤리경영을 강화하고 리스크 관리 시스템을 도입했습니다.
            """,
            
            "SK하이닉스": """
            반도체 생산 과정에서 물 재활용률을 90%까지 높였습니다.
            탄소 배출량을 전년 대비 20% 감소시켰습니다.
            직원 복지 프로그램을 강화하여 만족도가 상승했습니다.
            이사회 다양성을 증진하고 투명한 지배구조를 운영하고 있습니다.
            """
        }
        
        print("\n" + "="*60)
        print("Starting ESG Analysis...")
        print("="*60)
        
        results = []
        
        for company, report in reports.items():
            result = analyzer.analyze(company, report)
            
            if result:
                results.append(result)
                print(f"\n✓ {company} 분석 완료")
                print(f"  Environment: {result['environment_score']}")
                print(f"  Social: {result['social_score']}")
                print(f"  Governance: {result['governance_score']}")
                print(f"  Total ESG: {result['total_esg']:.1f}")
            
            # GPU 메모리 정리
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        print("\n" + "="*60)
        print("Analysis Summary")
        print("="*60)
        
        for result in results:
            print(f"\n{result['company']}: {result['total_esg']:.1f}점")
            print(result['analysis'])
        
        print("\n" + "="*60)
        print("Analysis Completed!")
        print("="*60)
        
    except Exception as e:
        print(f"\nFatal error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
