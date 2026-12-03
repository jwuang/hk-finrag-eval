"""Select local inference hardware without requiring a working PyTorch install."""

from importlib import import_module
from typing import Literal

from src.config import BASE_RERANKER

Device = Literal["cuda", "mps", "cpu"]


def detect_device() -> Device:
    try:
        torch = import_module("torch")
    except (ImportError, OSError, RuntimeError, ValueError):
        return "cpu"

    try:
        if torch.cuda.is_available():
            return "cuda"
    except (AttributeError, OSError, RuntimeError):
        pass
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except (AttributeError, OSError, RuntimeError):
        pass
    return "cpu"


def resolve_reranker_model(configured_model: str, device: str) -> str:
    if configured_model != "auto":
        return configured_model
    if device.split(":")[0] in {"cuda", "mps"}:
        return "BAAI/bge-reranker-v2-m3"
    return BASE_RERANKER
