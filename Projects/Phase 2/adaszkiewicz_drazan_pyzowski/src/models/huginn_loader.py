"""Loader and dynamic `num_steps` adapter for Huginn-3.5B (`tomg-group-umd/huginn-0125`)."""

from __future__ import annotations

import functools
from typing import Any, Dict, Tuple
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import LoopConfig
from src.utils.metrics_tracker import LoopMetricsTracker


def configure_huginn_loops(
    model: nn.Module,
    config: LoopConfig,
    tracker: LoopMetricsTracker,
) -> nn.Module:
    """Wrap Huginn's `forward` and `generate` methods to inject `num_steps=config.num_loops` by default.

    Huginn-0125 uses a (2, 4, 2) sandwich recurrent topology where `num_steps` (r) controls
    the number of recurrent core iterations at test time without reloading weights.
    """
    if not hasattr(model, "_orig_forward"):
        setattr(model, "_orig_forward", model.forward)
    if not hasattr(model, "_orig_generate"):
        setattr(model, "_orig_generate", model.generate)

    orig_forward = getattr(model, "_orig_forward")
    orig_generate = getattr(model, "_orig_generate")

    @functools.wraps(orig_forward)
    def wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        steps = kwargs.setdefault("num_steps", config.num_loops)
        tracker.record_loop_execution(
            configured_loops=config.num_loops,
            actual_loops=steps,
            rel_deltas=[],
            early_stopped=False,
            effective_depth=config.compute_effective_depth(total_layers=8, actual_loops=steps),
            mode="native_recurrent",
            layer_range="core[2:6] (2,4,2)",
        )
        return orig_forward(*args, **kwargs)

    @functools.wraps(orig_generate)
    def wrapped_generate(*args: Any, **kwargs: Any) -> Any:
        steps = kwargs.setdefault("num_steps", config.num_loops)
        tracker.record_loop_execution(
            configured_loops=config.num_loops,
            actual_loops=steps,
            rel_deltas=[],
            early_stopped=False,
            effective_depth=config.compute_effective_depth(total_layers=8, actual_loops=steps),
            mode="native_recurrent",
            layer_range="core[2:6] (2,4,2)",
        )
        return orig_generate(*args, **kwargs)

    model.forward = wrapped_forward  # type: ignore[method-assign]
    model.generate = wrapped_generate  # type: ignore[method-assign]
    setattr(model, "_loop_config", config)
    setattr(model, "_loop_tracker", tracker)
    return model


def _patch_huginn_v5_compat(model_id: str) -> None:
    """Apply lightweight compatibility shim for Huginn remote code under transformers v5+."""
    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    auto_map = getattr(hf_config, "auto_map", None) or {}
    if "AutoModelForCausalLM" in auto_map:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        model_cls = get_class_from_dynamic_module(auto_map["AutoModelForCausalLM"], model_id)
        tied = getattr(model_cls, "_tied_weights_keys", None)
        if isinstance(tied, list):
            if getattr(hf_config, "tie_word_embeddings", True):
                model_cls._tied_weights_keys = {k: "transformer.wte.weight" for k in tied}
            else:
                model_cls._tied_weights_keys = {}


def load_huginn_model(
    config: LoopConfig,
) -> Tuple[nn.Module, Any, LoopMetricsTracker]:
    """Load `tomg-group-umd/huginn-0125` and bind recurrent `num_steps` to `config.num_loops`."""
    model_id = config.model_name_or_path or "tomg-group-umd/huginn-0125"
    dtype = config.resolve_torch_dtype()

    _patch_huginn_v5_compat(model_id)

    load_kwargs: Dict[str, Any] = {
        "dtype": dtype,
        "trust_remote_code": True,
    }
    if config.load_in_4bit or config.load_in_8bit:
        load_kwargs["device_map"] = config.device_map
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=config.load_in_4bit,
            load_in_8bit=config.load_in_8bit,
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        # Load on CPU first, cast all FP32 checkpoint weights to BF16/FP16, then move to GPU
        # to avoid FP32 VRAM spikes on 12 GB GPUs.
        load_kwargs["low_cpu_mem_usage"] = True

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    if not (config.load_in_4bit or config.load_in_8bit):
        model = model.to(dtype=dtype)
        if config.device_map and config.device_map != "auto":
            model = model.to(config.device_map)
    model.eval()

    tracker = LoopMetricsTracker(total_layers=8)
    configure_huginn_loops(model, config=config, tracker=tracker)
    return model, tokenizer, tracker
