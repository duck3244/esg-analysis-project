#!/usr/bin/env python
"""
KoGPT2 ESG Analyzer (thin CLI wrapper)

Calls the canonical LLMESGAnalyzer in src/modeling/llm_analyzer.py with KoGPT2 as
the local model. Previously this script duplicated the model-loading + scoring
logic; consolidated here so there's a single source of truth.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import torch

from src.modeling.llm_analyzer import LLMESGAnalyzer


SAMPLE_REPORTS = {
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
        """,
}


def main():
    print("=" * 60)
    print("KoGPT2 ESG Analyzer (wrapping LLMESGAnalyzer)")
    print("=" * 60)

    analyzer = LLMESGAnalyzer(use_local=True)

    results = []
    for company, report in SAMPLE_REPORTS.items():
        print(f"\n{'-' * 60}\nAnalyzing: {company}")
        r = analyzer.analyze_report(report, company)
        if r:
            results.append(r)
            print(f"  Environment: {r['environment']['score']}")
            print(f"  Social:      {r['social']['score']}")
            print(f"  Governance:  {r['governance']['score']}")
            print(f"  Total ESG:   {r['total_esg']:.1f}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("Analysis Summary")
    print("=" * 60)
    for r in results:
        print(f"{r['company_name']}: {r['total_esg']:.1f}")


if __name__ == "__main__":
    main()
