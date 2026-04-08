from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass
class RuntimeModels:
    iopaint_managers: dict[tuple[str, str], object] | None = None
    florence_models: dict[str, tuple[object, object]] | None = None


class ModelRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models = RuntimeModels(iopaint_managers={}, florence_models={})

    def resolve_device(self, wanted: str) -> str:
        import torch

        if wanted == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return wanted

    def get_iopaint(self, model_name: str, device: str) -> object:
        import torch

        resolved_device = self.resolve_device(device)
        key = (model_name, resolved_device)
        with self._lock:
            manager = self._models.iopaint_managers.get(key)
            if manager is None:
                from iopaint.model_manager import ModelManager

                torch_device = torch.device(resolved_device)
                manager = ModelManager(name=model_name, device=torch_device)
                self._models.iopaint_managers[key] = manager
            return manager

    def get_florence(self, model_id: str = "microsoft/Florence-2-large") -> tuple[object, object]:
        import torch

        with self._lock:
            cached = self._models.florence_models.get(model_id)
            if cached is None:
                from transformers import AutoModelForCausalLM, AutoProcessor

                dev = "cuda:0" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
                model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True).to(dev)
                cached = (model, processor)
                self._models.florence_models[model_id] = cached
            return cached


REGISTRY = ModelRegistry()
