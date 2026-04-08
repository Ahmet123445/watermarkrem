from __future__ import annotations

from core.detector import WatermarkDetector


def test_detector_uses_manual_region(sample_frame):
    detector = WatermarkDetector(auto_detect=False)
    region = [10, 20, 30, 40]
    result = detector.detect([sample_frame], frame_size=(240, 320), manual_region=region)
    assert result.bbox == region
    assert result.source == "manual"


def test_detector_fallback_corner(sample_frame):
    detector = WatermarkDetector(auto_detect=False, corner="bottom-right", margin=5)
    result = detector.detect([sample_frame], frame_size=(240, 320), manual_region=None)
    x, y, w, h = result.bbox
    assert x >= 0 and y >= 0 and w > 0 and h > 0
    assert result.source == "fallback_corner"
