from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def sample_frame(tmp_path: Path) -> Path:
    import cv2

    img = np.full((240, 320, 3), 180, dtype=np.uint8)
    cv2.rectangle(img, (250, 200), (315, 235), (255, 255, 255), -1)
    out = tmp_path / "frame_00000001.png"
    cv2.imwrite(str(out), img)
    return out
