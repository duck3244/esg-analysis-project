from fastapi import APIRouter, HTTPException

from app.services import predictor

router = APIRouter()


@router.post("/test")
def predict_test():
    """Run the loaded model against the persisted test split."""
    if not predictor.is_loaded():
        raise HTTPException(409, "model not loaded — train first")
    result = predictor.predict_test()
    if "error" in result:
        raise HTTPException(400, result["error"])
    return result


@router.post("/reload")
def reload_model():
    ok = predictor.reload()
    return {"reloaded": ok, "model_loaded": predictor.is_loaded()}
