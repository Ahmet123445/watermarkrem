from __future__ import annotations

from pathlib import Path

from core.batch_processor import VIDEO_EXTS


def test_video_exts_contains_mp4():
    assert ".mp4" in VIDEO_EXTS
    assert isinstance(Path("a.mp4").suffix.lower(), str)
