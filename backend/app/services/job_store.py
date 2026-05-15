"""In-memory training job state. Single-user MVP — not persisted across restarts."""

from __future__ import annotations

import queue
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


_SENTINEL = object()


@dataclass
class TrainJob:
    id: str
    status: str = "pending"  # pending | running | completed | failed
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    return_code: Optional[int] = None
    error: Optional[str] = None
    proc = None  # subprocess.Popen
    lines: list = field(default_factory=list)
    log_queue: queue.Queue = field(default_factory=queue.Queue)
    last_metric: dict = field(default_factory=dict)

    def push_line(self, line: str):
        self.lines.append(line)
        if len(self.lines) > 5000:  # cap memory
            self.lines = self.lines[-5000:]
        self.log_queue.put(line)
        self._extract_metric(line)

    def close(self):
        self.log_queue.put(_SENTINEL)

    def _extract_metric(self, line: str):
        # Parse "Epoch [N/M] train=X val=Y lr=Z"
        if "Epoch [" in line and "train=" in line and "val=" in line:
            try:
                import re
                m = re.search(r"Epoch \[(\d+)/(\d+)\] train=([\d.]+) val=([\d.]+)", line)
                if m:
                    self.last_metric = {
                        "epoch": int(m.group(1)),
                        "total_epochs": int(m.group(2)),
                        "train_loss": float(m.group(3)),
                        "val_loss": float(m.group(4)),
                    }
            except Exception:
                pass


_JOBS: dict[str, TrainJob] = {}
_LOCK = threading.Lock()


def create() -> TrainJob:
    job_id = uuid.uuid4().hex[:8]
    job = TrainJob(id=job_id)
    with _LOCK:
        _JOBS[job_id] = job
    return job


def get(job_id: str) -> Optional[TrainJob]:
    return _JOBS.get(job_id)


def list_ids() -> list[str]:
    with _LOCK:
        return list(_JOBS.keys())


SENTINEL = _SENTINEL
