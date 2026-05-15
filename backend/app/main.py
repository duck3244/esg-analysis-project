"""FastAPI entry point.

Loads the LSTM model + scaler in `lifespan` so requests don't re-load. KoGPT2 is
lazy-loaded on the first /api/llm/analyze call (heavy ~500MB download).
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import data, eval as eval_router, health, llm, predict, train
from app.services import predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-load LSTM + scaler if they exist. Missing artifacts are fine — endpoints
    # will report `model_loaded: false` until preprocess + train have been run.
    predictor.try_load()
    yield


app = FastAPI(title="ESG Analysis API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite dev server
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["health"])
app.include_router(data.router, prefix="/api/data", tags=["data"])
app.include_router(train.router, prefix="/api/train", tags=["train"])
app.include_router(predict.router, prefix="/api/predict", tags=["predict"])
app.include_router(llm.router, prefix="/api/llm", tags=["llm"])
app.include_router(eval_router.router, prefix="/api/eval", tags=["eval"])
