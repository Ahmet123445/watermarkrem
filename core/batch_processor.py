from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.service import WatermarkRemovalService


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


@dataclass
class BatchResult:
    input_path: Path
    output_path: Path | None
    ok: bool
    error: str | None = None


class BatchProcessor:
    def __init__(self, service: "WatermarkRemovalService") -> None:
        self.service = service

    def process_folder(self, input_dir: str | Path, output_dir: str | Path, manual_region: list[int] | None = None) -> list[BatchResult]:
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results: list[BatchResult] = []
        files = [p for p in sorted(input_dir.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
        for file_path in files:
            out_path = output_dir / f"{file_path.stem}{self.service.config.video.output_suffix}{file_path.suffix}"
            try:
                self.service.process_video(file_path, out_path, manual_region=manual_region)
                results.append(BatchResult(input_path=file_path, output_path=out_path, ok=True))
            except Exception as e:
                results.append(BatchResult(input_path=file_path, output_path=None, ok=False, error=str(e)))
        return results
