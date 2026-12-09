"""Unified factory and reconfiguration API for all three Looped Transformer models."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional
from torch import nn

from src.config import LoopConfig, LoopMode, PresetBlock
from src.models.huginn_loader import configure_huginn_loops, load_huginn_model
from src.models.ouro_loader import configure_ouro_loops, load_ouro_model
from src.models.qwen_loop import apply_qwen_loop_wrapper, load_qwen_looped_model, unwrap_qwen_loop
from src.utils.metrics_tracker import LoopMetricsTracker


@dataclass
class LoopedModelBundle:
    """Container returned by `load_looped_model` for convenient evaluation and reconfiguration."""

    model: nn.Module
    tokenizer: Any
    config: LoopConfig
    tracker: LoopMetricsTracker


def load_looped_model(config: LoopConfig) -> LoopedModelBundle:
    """Load any supported model ('qwen3', 'huginn', or 'ouro') with a unified interface."""
    if config.model_type == "qwen3":
        model, tokenizer, tracker = load_qwen_looped_model(config)
    elif config.model_type == "huginn":
        model, tokenizer, tracker = load_huginn_model(config)
    elif config.model_type == "ouro":
        model, tokenizer, tracker = load_ouro_model(config)
    else:
        raise ValueError(f"Unsupported model_type: {config.model_type}")

    return LoopedModelBundle(
        model=model,
        tokenizer=tokenizer,
        config=config,
        tracker=tracker,
    )


def reconfigure_loop(
    bundle: LoopedModelBundle,
    *,
    num_loops: Optional[int] = None,
    layer_start: Optional[int] = None,
    layer_end: Optional[int] = None,
    preset_block: Optional[PresetBlock] = None,
    mode: Optional[LoopMode] = None,
    prefill_only: Optional[bool] = None,
    halt_eps: Optional[float] = None,
    ouro_exit_threshold: Optional[float] = None,
) -> LoopConfig:
    """Reconfigure loop depth, layer window, or stabilization mode in-place without reloading weights."""
    updates = {}
    if num_loops is not None:
        updates["num_loops"] = num_loops
    if layer_start is not None:
        updates["layer_start"] = layer_start
        updates["preset_block"] = None
    if layer_end is not None:
        updates["layer_end"] = layer_end
        updates["preset_block"] = None
    if preset_block is not None:
        updates["preset_block"] = preset_block
    if mode is not None:
        updates["mode"] = mode
    if prefill_only is not None:
        updates["prefill_only"] = prefill_only
    if halt_eps is not None:
        updates["halt_eps"] = halt_eps
    if ouro_exit_threshold is not None:
        updates["ouro_exit_threshold"] = ouro_exit_threshold

    new_cfg = replace(bundle.config, **updates)
    new_cfg.__post_init__()
    bundle.config = new_cfg

    if new_cfg.model_type == "qwen3":
        apply_qwen_loop_wrapper(bundle.model, config=new_cfg, tracker=bundle.tracker)
    elif new_cfg.model_type == "huginn":
        configure_huginn_loops(bundle.model, config=new_cfg, tracker=bundle.tracker)
    elif new_cfg.model_type == "ouro":
        configure_ouro_loops(bundle.model, config=new_cfg, tracker=bundle.tracker)

    return new_cfg


__all__ = [
    "LoopedModelBundle",
    "load_looped_model",
    "reconfigure_loop",
    "apply_qwen_loop_wrapper",
    "unwrap_qwen_loop",
    "configure_huginn_loops",
    "configure_ouro_loops",
]
