from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from models.model_manager import REGISTRY


@dataclass
class InpaintParams:
    model: str
    device: str


class Inpainter:
    def __init__(self, model: str = "lama", device: str = "auto") -> None:
        self.params = InpaintParams(model=model, device=device)
        self._manager = None

    def _get_manager(self):
        if self.params.model == "propainter":
            raise NotImplementedError(
                "ProPainter adapter is not wired yet in this build. "
                "Use --model lama for now."
            )
        if self._manager is None:
            self._manager = REGISTRY.get_iopaint(self.params.model, self.params.device)
        return self._manager

    def inpaint_frame(self, rgb_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        manager = self._get_manager()
        from iopaint.schema import InpaintRequest

        req = InpaintRequest(
            hd_strategy="Original",
            sd_keep_unmasked_area=True,
        )

        # IOPaint expects RGB image + single-channel mask (255 masked)
        bgr_result = manager(rgb_image, mask, req)
        return cv2.cvtColor(bgr_result, cv2.COLOR_BGR2RGB)

    def inpaint_batch(self, rgb_images: list[np.ndarray], masks: list[np.ndarray]) -> list[np.ndarray]:
        if len(rgb_images) != len(masks):
            raise ValueError("rgb_images and masks length mismatch")
        out = []
        for img, mask in zip(rgb_images, masks):
            out.append(self.inpaint_frame(img, mask))
        return out
