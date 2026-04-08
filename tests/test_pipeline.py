from __future__ import annotations

from core.video_pipeline import VideoPipeline


def test_video_pipeline_class_exists():
    # Avoid hard ffmpeg dependency during unit tests.
    assert callable(VideoPipeline)
