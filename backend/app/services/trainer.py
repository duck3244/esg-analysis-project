"""Run train.py as a subprocess and stream its stdout into the job's log queue.

Subprocess (vs in-process thread) keeps GPU memory clean and matches CLI behavior.
After completion, predictor is reloaded so /api/predict picks up new weights.
"""

import os
import subprocess
import sys
import threading
from datetime import datetime

from app.paths import BACKEND_DIR
from app.services import job_store, predictor


def start() -> str:
    job = job_store.create()

    def run():
        job.status = "running"
        job.started_at = datetime.utcnow()
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        try:
            job.proc = subprocess.Popen(
                [sys.executable, "-u", "train.py"],
                cwd=str(BACKEND_DIR), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            for line in iter(job.proc.stdout.readline, ""):
                line = line.rstrip()
                if line:
                    job.push_line(line)
            job.proc.wait()
            job.return_code = job.proc.returncode
            job.status = "completed" if job.return_code == 0 else "failed"
        except Exception as e:
            job.status = "failed"
            job.error = str(e)
        finally:
            job.finished_at = datetime.utcnow()
            if job.status == "completed":
                # Refresh in-memory model with new checkpoint
                try:
                    predictor.reload()
                except Exception as e:
                    job.error = f"model reload failed: {e}"
            job.close()

    threading.Thread(target=run, daemon=True).start()
    return job.id
