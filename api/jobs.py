from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass
class JobState:
    job_id: str
    status: str = "queued"
    progress: float = 0.0
    message: str = "queued"
    output_file: str | None = None
    error: str | None = None


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()

    def create(self, job_id: str) -> JobState:
        with self._lock:
            st = JobState(job_id=job_id)
            self._jobs[job_id] = st
            return st

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **kwargs) -> None:
        with self._lock:
            state = self._jobs[job_id]
            for k, v in kwargs.items():
                setattr(state, k, v)

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)


JOBS = JobStore()
