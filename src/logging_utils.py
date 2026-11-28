"""Shared logging, safe JSON loading, checkpoint loading, and canonical emotion labels."""

import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import torch

EMOTION_LABELS: List[str] = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise",
]

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root console logging once for CLI scripts and the local API server."""
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        root.addHandler(handler)
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Return a module logger, ensuring at least a NullHandler is attached by library callers."""
    return logging.getLogger(name)


def load_json_file(path: Path, logger: Optional[logging.Logger] = None) -> Dict[str, Any]:
    """Read a JSON object from disk, logging a clear warning instead of silently swallowing errors."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if logger is not None:
            logger.warning("Failed to read JSON file '%s': %s", path, exc)
        return {}
    if not isinstance(data, dict):
        if logger is not None:
            logger.warning("Expected JSON object in '%s', got %s", path, type(data).__name__)
        return {}
    return data


def load_checkpoint_state_dict(
    checkpoint_path: Path,
    map_location: Any = "cpu",
) -> Dict[str, Any]:
    """Load a PyTorch checkpoint and unwrap nested {'model_state_dict': ...} envelopes."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    state = torch.load(str(path), map_location=map_location, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        return state["model_state_dict"]
    return state


def resolve_torch_device(
    device_str: str = "",
    logger: Optional[logging.Logger] = None,
) -> torch.device:
    """Resolve requested compute device and fall back safely to CPU if CUDA is unavailable."""
    requested = (device_str or "").strip().lower()
    if not requested:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        if logger is not None:
            logger.warning("CUDA device '%s' requested but unavailable; falling back to CPU.", device_str)
        return torch.device("cpu")
    return torch.device(requested)
