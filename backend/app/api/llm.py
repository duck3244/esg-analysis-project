from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.services import llm_service

router = APIRouter()


class AnalyzeRequest(BaseModel):
    company_name: str = Field(min_length=1, max_length=200)
    report_text: str = Field(min_length=10)


@router.post("/analyze")
def analyze(req: AnalyzeRequest):
    analyzer = llm_service.get()
    result = analyzer.analyze_report(req.report_text, req.company_name)
    return result


@router.get("/status")
def status():
    return {"loaded": llm_service.is_ready()}
