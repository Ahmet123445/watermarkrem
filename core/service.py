from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Callable

import cv2

from core.config import AppConfig
from core.detector import DetectionResult, WatermarkDetector
from core.inpainter import Inpainter
from core.masks import bbox_to_mask
from core.video_pipeline import VideoPipeline


class WatermarkRemovalService:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.video = VideoPipeline()
        self.detector = WatermarkDetector(
            auto_detect=config.watermark.auto_detect,
            corner=config.watermark.corner,
            margin=config.watermark.margin,
            roi_ratio=config.watermark.detect_roi_ratio,
            min_area_ratio=config.watermark.detect_min_area_ratio,
            max_area_ratio=config.watermark.detect_max_area_ratio,
        )
        self.inpainter = Inpainter(model=config.inpainting.model, device=config.inpainting.device)

    def detect_only(self, input_video: str | Path, manual_region: list[int] | None = None) -> DetectionResult:
        metadata = self.video.probe(input_video)
        stream = metadata["_video_stream"]
        h, w = int(stream["height"]), int(stream["width"])

        temp_root = Path(self.config.video.temp_dir) / f"detect_{uuid.uuid4().hex[:8]}"
        probe_dir = temp_root / "probe"
        try:
            probe_frames = self.video.sample_probe_frames(input_video, probe_dir, self.config.watermark.detect_probe_frames)
            return self.detector.detect(probe_frames, frame_size=(h, w), manual_region=manual_region)
        finally:
            if temp_root.exists():
                shutil.rmtree(temp_root, ignore_errors=True)

    def process_video(
        self,
        input_video: str | Path,
        output_video: str | Path | None = None,
        manual_region: list[int] | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> Path:
        input_video = Path(input_video)
        if output_video is None:
            output_video = input_video.with_name(f"{input_video.stem}{self.config.video.output_suffix}{input_video.suffix}")
        output_video = Path(output_video)

        metadata = self.video.probe(input_video)
        stream = metadata["_video_stream"]
        h, w = int(stream["height"]), int(stream["width"])

        job_root = Path(self.config.video.temp_dir) / f"job_{uuid.uuid4().hex[:8]}"
        raw_dir = job_root / "raw"
        processed_dir = job_root / "processed"
        probe_dir = job_root / "probe"
        processed_dir.mkdir(parents=True, exist_ok=True)

        try:
            if progress_cb:
                progress_cb(0.05, "Extracting frames")
            frames = self.video.extract_frames(input_video, raw_dir)
            if not frames:
                raise RuntimeError("No frames extracted")

            if progress_cb:
                progress_cb(0.15, "Detecting watermark")
            probe_frames = frames[: self.config.watermark.detect_probe_frames]
            if not probe_frames:
                probe_frames = self.video.sample_probe_frames(input_video, probe_dir, self.config.watermark.detect_probe_frames)
            det = self.detector.detect(probe_frames, frame_size=(h, w), manual_region=manual_region or self.config.watermark.region)

            mask = bbox_to_mask(h, w, det.bbox, dilate_px=5, feather_px=3)
            total = len(frames)
            batch_size = max(1, self.config.inpainting.batch_size)

            for i in range(0, total, batch_size):
                batch_paths = frames[i : i + batch_size]
                rgb_frames = []
                for p in batch_paths:
                    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise RuntimeError(f"Failed to read frame: {p}")
                    rgb_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

                masks = [mask for _ in rgb_frames]
                cleaned = self.inpainter.inpaint_batch(rgb_frames, masks)

                for src, out in zip(batch_paths, cleaned):
                    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                    out_path = processed_dir / src.name
                    ok = cv2.imwrite(str(out_path), out_bgr)
                    if not ok:
                        raise RuntimeError(f"Failed to write frame: {out_path}")

                if progress_cb:
                    ratio = 0.15 + 0.75 * min(1.0, (i + len(batch_paths)) / total)
                    progress_cb(ratio, "Inpainting frames")

            if progress_cb:
                progress_cb(0.93, "Reassembling video")
            self.video.reassemble_video(
                processed_frames_dir=processed_dir,
                input_video=input_video,
                output_video=output_video,
                metadata=metadata,
                preserve_audio=self.config.video.preserve_audio,
            )

            if progress_cb:
                progress_cb(1.0, "Completed")
            return output_video
        finally:
            if job_root.exists():
                shutil.rmtree(job_root, ignore_errors=True)
