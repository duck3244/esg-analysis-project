import asyncio
import queue

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from app.services import job_store, trainer

router = APIRouter()


@router.post("/start")
def start():
    job_id = trainer.start()
    return {"job_id": job_id, "status": "pending"}


@router.get("/jobs")
def list_jobs():
    return {"ids": job_store.list_ids()}


@router.get("/{job_id}/status")
def status(job_id: str):
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return {
        "id": job.id,
        "status": job.status,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "return_code": job.return_code,
        "error": job.error,
        "last_metric": job.last_metric,
        "lines_captured": len(job.lines),
    }


@router.get("/{job_id}/logs")
async def stream_logs(job_id: str):
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")

    async def gen():
        # Replay buffered lines first
        for line in list(job.lines):
            yield {"event": "log", "data": line}
        # If job is already finished, end the stream
        if job.status in ("completed", "failed"):
            yield {"event": "done", "data": job.status}
            return
        # Live tail
        loop = asyncio.get_event_loop()
        while True:
            try:
                line = await loop.run_in_executor(None, job.log_queue.get, True, 30)
            except queue.Empty:
                yield {"event": "ping", "data": ""}
                continue
            if line is job_store.SENTINEL:
                yield {"event": "done", "data": job.status}
                return
            yield {"event": "log", "data": line}

    return EventSourceResponse(gen())
