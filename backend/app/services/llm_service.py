"""Lazy KoGPT2 loader. First call to /api/llm/analyze pays the cold-start cost
(~5–10s + initial weight download); subsequent calls reuse the instance."""

from __future__ import annotations

import sys
import threading
from typing import Optional

from app.paths import BACKEND_DIR

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


_INSTANCE = None
_LOCK = threading.Lock()


def get():
    global _INSTANCE
    if _INSTANCE is None:
        with _LOCK:
            if _INSTANCE is None:
                from src.modeling.llm_analyzer import LLMESGAnalyzer
                _INSTANCE = LLMESGAnalyzer(use_local=True)
    return _INSTANCE


def is_ready() -> bool:
    return _INSTANCE is not None
