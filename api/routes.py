from __future__ import annotations

import shutil
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from api.jobs import JOBS
from api.schemas import DetectRequest, DetectResponse, RemoveResponse, StatusResponse
from core.config import load_config
from core.service import WatermarkRemovalService

router = APIRouter()
CONFIG = load_config()
SERVICE = WatermarkRemovalService(CONFIG)
JOB_ROOT = Path(CONFIG.video.temp_dir) / "api_jobs"
JOB_ROOT.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = int(CONFIG.api.max_upload_mb) * 1024 * 1024


def _parse_region(region_text: str | None) -> list[int] | None:
    if not region_text:
        return None
    parts = [p.strip() for p in region_text.split(",")]
    if len(parts) != 4:
        raise HTTPException(status_code=400, detail="region must be x,y,w,h")
    try:
        return [int(v) for v in parts]
    except ValueError as e:
        raise HTTPException(status_code=400, detail="region must contain integers") from e


def _build_service(model_name: str | None) -> WatermarkRemovalService:
    if model_name:
        cfg = load_config(overrides={"inpainting": {"model": model_name}})
        return WatermarkRemovalService(cfg)
    return SERVICE


def _run_job(job_id: str, input_path: Path, output_path: Path, model_name: str | None, region: list[int] | None) -> None:
    try:
        JOBS.update(job_id, status="running", message="started")
        service = _build_service(model_name)

        def progress_cb(p: float, msg: str) -> None:
            JOBS.update(job_id, progress=float(p), message=msg)

        service.process_video(input_path, output_path, manual_region=region, progress_cb=progress_cb)
        JOBS.update(job_id, status="done", progress=1.0, message="completed", output_file=str(output_path))
    except Exception as e:
        JOBS.update(job_id, status="failed", message="failed", error=str(e))


@router.post("/remove", response_model=RemoveResponse)
async def remove(
    video: UploadFile = File(...),
    model: str | None = Form(default=None),
    region: str | None = Form(default=None),
):
    job_id = uuid.uuid4().hex
    JOBS.create(job_id)
    job_dir = JOB_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    input_path = job_dir / (video.filename or "input.mp4")
    written = 0
    with open(input_path, "wb") as f:
        while True:
            chunk = await video.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail=f"file too large, max {CONFIG.api.max_upload_mb}MB")
            f.write(chunk)

    parsed_region = _parse_region(region)

    output_path = job_dir / f"{input_path.stem}{CONFIG.video.output_suffix}{input_path.suffix}"

    thread = threading.Thread(target=_run_job, args=(job_id, input_path, output_path, model, parsed_region), daemon=True)
    thread.start()
    return RemoveResponse(job_id=job_id)


@router.get("/status/{job_id}", response_model=StatusResponse)
def status(job_id: str):
    state = JOBS.get(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="job not found")
    return StatusResponse(
        job_id=state.job_id,
        status=state.status,
        progress=state.progress,
        message=state.message,
        output_file=state.output_file,
        error=state.error,
    )


@router.get("/download/{job_id}")
def download(job_id: str):
    state = JOBS.get(job_id)
    if not state or not state.output_file:
        raise HTTPException(status_code=404, detail="output not found")
    return FileResponse(path=state.output_file, filename=Path(state.output_file).name, media_type="video/mp4")


@router.delete("/job/{job_id}")
def delete_job(job_id: str):
    state = JOBS.get(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="job not found")

    job_dir = JOB_ROOT / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    JOBS.delete(job_id)
    return {"ok": True}


@router.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest):
    input_path = Path(req.input_path)
    if not input_path.exists():
        raise HTTPException(status_code=404, detail="input video not found")

    det = SERVICE.detect_only(input_path, manual_region=req.region)
    return DetectResponse(bbox=det.bbox, source=det.source, confidence=det.confidence)
