from fastapi import APIRouter

from app.services import predictor

router = APIRouter()


@router.get("/api/health")
def health():
    return {
        "ok": True,
        "model_loaded": predictor.is_loaded(),
        "device": predictor.device_name(),
    }
