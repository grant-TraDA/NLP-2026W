"""Looped Transformers package for training-free and native recurrent LLM inference."""

from src.config import LoopConfig, PRESET_LAYER_BLOCKS
from src.models import LoopedModelBundle, load_looped_model, reconfigure_loop
from src.utils.metrics_tracker import LoopMetricsTracker, StepStats

__all__ = [
    "LoopConfig",
    "PRESET_LAYER_BLOCKS",
    "LoopedModelBundle",
    "load_looped_model",
    "reconfigure_loop",
    "LoopMetricsTracker",
    "StepStats",
]
