from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def bbox_to_mask(height: int, width: int, bbox: Iterable[int], dilate_px: int = 0, feather_px: int = 0) -> np.ndarray:
    x, y, w, h = [int(v) for v in bbox]
    x = max(0, x)
    y = max(0, y)
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y : y + h, x : x + w] = 255

    if dilate_px > 0:
        kernel = np.ones((dilate_px, dilate_px), dtype=np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

    if feather_px > 0:
        k = feather_px * 2 + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask


def corner_bbox(height: int, width: int, corner: str, margin: int, default_w: int = 180, default_h: int = 80) -> list[int]:
    w = min(default_w, max(20, width // 6))
    h = min(default_h, max(20, height // 10))
    m = max(0, margin)

    if corner == "top-left":
        return [m, m, w, h]
    if corner == "top-right":
        return [max(0, width - w - m), m, w, h]
    if corner == "bottom-left":
        return [m, max(0, height - h - m), w, h]
    return [max(0, width - w - m), max(0, height - h - m), w, h]
