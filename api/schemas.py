from __future__ import annotations

from pydantic import BaseModel


class RemoveResponse(BaseModel):
    job_id: str


class StatusResponse(BaseModel):
    job_id: str
    status: str
    progress: float
    message: str
    output_file: str | None = None
    error: str | None = None


class DetectRequest(BaseModel):
    input_path: str
    region: list[int] | None = None


class DetectResponse(BaseModel):
    bbox: list[int]
    source: str
    confidence: float
