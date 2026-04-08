from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from core.masks import corner_bbox


@dataclass
class DetectionResult:
    bbox: list[int]
    source: str
    confidence: float


def _xyxy_to_xywh(box: list[float]) -> list[int]:
    x1, y1, x2, y2 = box
    return [int(x1), int(y1), int(max(1, x2 - x1)), int(max(1, y2 - y1))]


def _box_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


class WatermarkDetector:
    def __init__(
        self,
        auto_detect: bool = True,
        corner: str = "bottom-right",
        margin: int = 10,
        roi_ratio: float = 0.4,
        min_area_ratio: float = 0.00002,
        max_area_ratio: float = 0.1,
    ) -> None:
        self.auto_detect = auto_detect
        self.corner = corner
        self.margin = margin
        self.roi_ratio = roi_ratio
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio

    def detect(
        self,
        frame_paths: list[Path],
        frame_size: tuple[int, int],
        manual_region: list[int] | None = None,
    ) -> DetectionResult:
        h, w = frame_size
        if manual_region:
            return DetectionResult(bbox=manual_region, source="manual", confidence=1.0)

        if self.auto_detect:
            detected = self._detect_with_florence(frame_paths)
            if detected:
                return detected

        return DetectionResult(
            bbox=corner_bbox(height=h, width=w, corner=self.corner, margin=self.margin),
            source="fallback_corner",
            confidence=0.2,
        )

    def _detect_with_florence(self, frame_paths: list[Path]) -> DetectionResult | None:
        if not frame_paths:
            return None

        try:
            from models.model_manager import REGISTRY

            model, processor = REGISTRY.get_florence()
            device = next(model.parameters()).device
            dtype = next(model.parameters()).dtype
        except Exception:
            return None

        candidates: list[list[int]] = []
        scores: list[float] = []

        for frame_path in frame_paths:
            image = Image.open(frame_path).convert("RGB")
            image_size = (image.width, image.height)
            crop_img, offset = self._crop_corner_roi(image)
            crop_size = (crop_img.width, crop_img.height)

            for task_prompt in ("<OCR_WITH_REGION>", "<REGION_PROPOSAL>"):
                try:
                    inputs = processor(text=task_prompt, images=crop_img, return_tensors="pt").to(device, dtype)
                    ids = model.generate(
                        input_ids=inputs["input_ids"],
                        pixel_values=inputs["pixel_values"],
                        max_new_tokens=512,
                        num_beams=3,
                        do_sample=False,
                    )
                    generated_text = processor.batch_decode(ids, skip_special_tokens=False)[0]
                    parsed = processor.post_process_generation(generated_text, task=task_prompt, image_size=crop_size)
                except Exception:
                    continue

                boxes: list[list[int]] = []
                if task_prompt == "<OCR_WITH_REGION>":
                    quad_boxes = parsed.get("<OCR_WITH_REGION>", {}).get("quad_boxes", [])
                    for qb in quad_boxes:
                        xs = [qb[0], qb[2], qb[4], qb[6]]
                        ys = [qb[1], qb[3], qb[5], qb[7]]
                        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                        boxes.append([int(x1), int(y1), int(x2), int(y2)])
                else:
                    raw = parsed.get("<REGION_PROPOSAL>", {}).get("bboxes", [])
                    boxes.extend([[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in raw])

                boxes = [self._shift_box(b, offset) for b in boxes]
                boxes = [b for b in boxes if self._valid_candidate(b, image_size)]

                if boxes:
                    best = self._select_corner_candidate(boxes, image_size)
                    candidates.append(_xyxy_to_xywh(best))
                    scores.append(0.7 if task_prompt == "<OCR_WITH_REGION>" else 0.55)
                    break

        if not candidates:
            return None

        stable = self._stable_box(candidates)
        confidence = float(np.mean(scores))
        return DetectionResult(bbox=stable, source="florence", confidence=confidence)

    def _select_corner_candidate(self, boxes: list[list[int]], image_size: tuple[int, int]) -> list[int]:
        width, height = image_size
        cx_target = width * 0.92
        cy_target = height * 0.92

        def score(box: list[int]) -> float:
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            dist = ((cx - cx_target) ** 2 + (cy - cy_target) ** 2) ** 0.5
            area = max(1, (x2 - x1) * (y2 - y1))
            area_penalty = min(area / (width * height), 0.2)
            return -dist - (area_penalty * 1000.0)

        return max(boxes, key=score)

    def _crop_corner_roi(self, image: Image.Image) -> tuple[Image.Image, tuple[int, int]]:
        w, h = image.size
        rw = max(40, int(w * self.roi_ratio))
        rh = max(40, int(h * self.roi_ratio))

        if self.corner == "top-left":
            x0, y0 = 0, 0
        elif self.corner == "top-right":
            x0, y0 = w - rw, 0
        elif self.corner == "bottom-left":
            x0, y0 = 0, h - rh
        else:
            x0, y0 = w - rw, h - rh

        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(w, x0 + rw)
        y1 = min(h, y0 + rh)
        return image.crop((x0, y0, x1, y1)), (x0, y0)

    def _shift_box(self, box: list[int], offset: tuple[int, int]) -> list[int]:
        ox, oy = offset
        return [box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy]

    def _valid_candidate(self, box: list[int], image_size: tuple[int, int]) -> bool:
        width, height = image_size
        x1, y1, x2, y2 = box
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        area_ratio = (bw * bh) / float(width * height)
        if area_ratio < self.min_area_ratio or area_ratio > self.max_area_ratio:
            return False
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            return False
        return True

    def _stable_box(self, boxes: list[list[int]]) -> list[int]:
        if len(boxes) == 1:
            return boxes[0]
        best_box = boxes[0]
        best_score = -1.0
        for i, box in enumerate(boxes):
            iou_sum = 0.0
            for j, other in enumerate(boxes):
                if i == j:
                    continue
                iou_sum += _box_iou(box, other)
            if iou_sum > best_score:
                best_score = iou_sum
                best_box = box
        return best_box
