from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse

from app.paths import REPORTS_DIR, VIZ_DIR

router = APIRouter()

_ALLOWED_PLOTS = {"predictions", "error_distribution"}


@router.get("/report", response_class=PlainTextResponse)
def report():
    p = REPORTS_DIR / "evaluation_report.md"
    if not p.exists():
        raise HTTPException(404, "report not found — run evaluator first")
    return p.read_text(encoding="utf-8")


@router.get("/plot/{name}")
def plot(name: str):
    if name not in _ALLOWED_PLOTS:
        raise HTTPException(404, f"unknown plot: {name}")
    p = VIZ_DIR / f"{name}.png"
    if not p.exists():
        raise HTTPException(404, "plot not found — run evaluator first")
    return FileResponse(p, media_type="image/png")
