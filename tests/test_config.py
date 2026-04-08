from __future__ import annotations

import pytest

pytest.importorskip("yaml")

from core.config import load_config


def test_env_override_applies(monkeypatch):
    monkeypatch.setenv("WMR__INPAINTING__DEVICE", "cpu")
    monkeypatch.setenv("WMR__WATERMARK__REGION", "10,20,30,40")
    cfg = load_config("config.yaml")
    assert cfg.inpainting.device == "cpu"
    assert cfg.watermark.region == [10, 20, 30, 40]
