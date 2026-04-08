from __future__ import annotations

import numpy as np

from core.inpainter import Inpainter
from core.masks import bbox_to_mask


def test_mask_generation_shape():
    mask = bbox_to_mask(100, 200, [150, 70, 30, 20], dilate_px=3, feather_px=1)
    assert mask.shape == (100, 200)
    assert mask.dtype == np.uint8
    assert int(mask.max()) > 0


def test_inpainter_batch_len_mismatch_raises():
    inpainter = Inpainter(model="lama", device="cpu")
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    try:
        inpainter.inpaint_batch([img], [mask, mask])
    except ValueError:
        return
    assert False, "Expected ValueError"


def test_propainter_not_implemented_yet():
    inpainter = Inpainter(model="propainter", device="cpu")
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    try:
        inpainter.inpaint_frame(img, mask)
    except NotImplementedError:
        return
    assert False, "Expected NotImplementedError"
