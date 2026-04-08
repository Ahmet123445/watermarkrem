from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class WatermarkConfig:
    auto_detect: bool = True
    region: list[int] | None = None
    corner: str = "bottom-right"
    margin: int = 10
    detect_probe_frames: int = 8
    detect_roi_ratio: float = 0.4
    detect_min_area_ratio: float = 0.00002
    detect_max_area_ratio: float = 0.1


@dataclass
class InpaintingConfig:
    model: str = "lama"
    device: str = "auto"
    batch_size: int = 8


@dataclass
class VideoConfig:
    temp_dir: str = "./.tmp/wm_remover"
    preserve_audio: bool = True
    output_suffix: str = "_clean"


@dataclass
class ApiConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    max_upload_mb: int = 500


@dataclass
class AppConfig:
    watermark: WatermarkConfig
    inpainting: InpaintingConfig
    video: VideoConfig
    api: ApiConfig


def _parse_value(raw: str) -> Any:
    text = raw.strip()
    low = text.lower()
    if low in {"true", "false"}:
        return low == "true"
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return int(text)
    if "," in text and all(t.strip().lstrip("-").isdigit() for t in text.split(",")):
        return [int(t.strip()) for t in text.split(",")]
    return text


def _deep_set(data: dict[str, Any], keys: list[str], value: Any) -> None:
    current = data
    for key in keys[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    current[keys[-1]] = value


def _apply_env_overrides(data: dict[str, Any], prefix: str = "WMR__") -> dict[str, Any]:
    out = {**data}
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        path = key[len(prefix) :].lower().split("__")
        _deep_set(out, path, _parse_value(value))
    return out


def _merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(config_path: str | Path = "config.yaml", overrides: dict[str, Any] | None = None) -> AppConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        file_cfg = yaml.safe_load(f) or {}

    file_cfg = _apply_env_overrides(file_cfg)
    if overrides:
        file_cfg = _merge(file_cfg, overrides)

    watermark = WatermarkConfig(**file_cfg.get("watermark", {}))
    inpainting = InpaintingConfig(**file_cfg.get("inpainting", {}))
    video = VideoConfig(**file_cfg.get("video", {}))
    api = ApiConfig(**file_cfg.get("api", {}))
    return AppConfig(watermark=watermark, inpainting=inpainting, video=video, api=api)
