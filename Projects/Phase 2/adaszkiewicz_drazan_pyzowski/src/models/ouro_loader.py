"""Loader and configuration adapter for Ouro-2.6B (`ByteDance/Ouro-2.6B`)."""

from __future__ import annotations

import functools
import inspect
import sys
from typing import Any, Dict, Tuple
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import LoopConfig
from src.utils.metrics_tracker import LoopMetricsTracker


def configure_ouro_loops(
    model: nn.Module,
    config: LoopConfig,
    tracker: LoopMetricsTracker,
) -> nn.Module:
    """Update Ouro's `total_ut_steps` (T) and `early_exit_threshold` (Q-Exit gate) in-place.

    Ouro-2.6B is a Whole-Stack LoopLM trained up to T_max = 4 recurrent steps.
    Setting `early_exit_threshold = 1.0` runs all `total_ut_steps` iterations; values < 1.0
    enable dynamic early halting via Ouro's built-in Q-Exit gate.
    """
    exit_threshold = (
        config.halt_eps if config.halt_eps is not None else config.ouro_exit_threshold
    )

    for target in (model, getattr(model, "model", None)):
        if target is not None and hasattr(target, "config"):
            target.config.total_ut_steps = config.num_loops
            target.config.early_exit_threshold = exit_threshold
        if target is not None:
            if hasattr(target, "total_ut_steps"):
                setattr(target, "total_ut_steps", config.num_loops)
            if hasattr(target, "early_exit_threshold"):
                setattr(target, "early_exit_threshold", exit_threshold)

    total_layers = int(getattr(model.config, "num_hidden_layers", 48))
    tracker.total_layers = total_layers

    if not hasattr(model, "_orig_forward"):
        setattr(model, "_orig_forward", model.forward)
    orig_forward = getattr(model, "_orig_forward")

    @functools.wraps(orig_forward)
    def wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        tracker.record_loop_execution(
            configured_loops=config.num_loops,
            actual_loops=config.num_loops,
            rel_deltas=[],
            early_stopped=(exit_threshold < 1.0),
            effective_depth=config.compute_effective_depth(
                total_layers=total_layers, actual_loops=config.num_loops
            ),
            mode="native_ut_loop",
            layer_range=f"whole_stack[0:{total_layers - 1}]",
        )
        return orig_forward(*args, **kwargs)

    model.forward = wrapped_forward  # type: ignore[method-assign]
    setattr(model, "_loop_config", config)
    setattr(model, "_loop_tracker", tracker)
    return model


def _patch_ouro_v5_compat(model_id: str, hf_config: Any, tokenizer: Any) -> None:
    """Apply lightweight compatibility shims for Ouro remote code under transformers v5+."""
    if not hasattr(hf_config, "pad_token_id"):
        hf_config.pad_token_id = tokenizer.pad_token_id

    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    if "default" not in ROPE_INIT_FUNCTIONS:
        def _default_rope_init(config: Any, device: Any = None, seq_len: Any = None, **rope_kwargs: Any):
            base = getattr(config, "rope_theta", None)
            if base is None:
                rp = getattr(config, "rope_parameters", None) or {}
                base = rp.get("rope_theta", 10000.0)
            head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
            partial = float(getattr(config, "partial_rotary_factor", 1.0))
            dim = int(head_dim * partial)
            inv_freq = 1.0 / (
                float(base) ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float32) / dim)
            )
            return inv_freq, 1.0

        ROPE_INIT_FUNCTIONS["default"] = _default_rope_init

    auto_map = getattr(hf_config, "auto_map", None) or {}
    if "AutoModelForCausalLM" in auto_map:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        model_cls = get_class_from_dynamic_module(auto_map["AutoModelForCausalLM"], model_id)
        tied = getattr(model_cls, "_tied_weights_keys", None)
        if isinstance(tied, list):
            if getattr(hf_config, "tie_word_embeddings", False):
                model_cls._tied_weights_keys = {k: "model.embed_tokens.weight" for k in tied}
            else:
                model_cls._tied_weights_keys = {}

        ouro_mod = sys.modules.get(model_cls.__module__)
        if ouro_mod is not None:
            for fn_name in ("create_causal_mask", "create_sliding_window_causal_mask"):
                orig_fn = getattr(ouro_mod, fn_name, None)
                if orig_fn is not None and not getattr(orig_fn, "_ouro_v5_patched", False):
                    def _make_wrapper(fn: Any):
                        sig_params = set(inspect.signature(fn).parameters.keys())

                        @functools.wraps(fn)
                        def _wrapped(*args: Any, **kwargs: Any) -> Any:
                            if "input_embeds" in kwargs and "inputs_embeds" not in kwargs and "inputs_embeds" in sig_params:
                                kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
                            if "cache_position" in kwargs and "cache_position" not in sig_params:
                                cp = kwargs.pop("cache_position")
                                if cp is not None and "position_ids" in sig_params and kwargs.get("position_ids") is None:
                                    kwargs["position_ids"] = cp.unsqueeze(0) if cp.ndim == 1 else cp
                            filtered = {k: v for k, v in kwargs.items() if k in sig_params}
                            return fn(*args, **filtered)
                        setattr(_wrapped, "_ouro_v5_patched", True)
                        return _wrapped
                    setattr(ouro_mod, fn_name, _make_wrapper(orig_fn))


def load_ouro_model(
    config: LoopConfig,
) -> Tuple[nn.Module, Any, LoopMetricsTracker]:
    """Load `ByteDance/Ouro-2.6B` with custom `total_ut_steps` and `early_exit_threshold`."""
    model_id = config.model_name_or_path or "ByteDance/Ouro-2.6B"
    dtype = config.resolve_torch_dtype()

    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    hf_config.total_ut_steps = config.num_loops
    hf_config.early_exit_threshold = (
        config.halt_eps if config.halt_eps is not None else config.ouro_exit_threshold
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    _patch_ouro_v5_compat(model_id, hf_config, tokenizer)

    load_kwargs: Dict[str, Any] = {
        "config": hf_config,
        "device_map": config.device_map,
        "dtype": dtype,
        "trust_remote_code": True,
    }
    if config.load_in_4bit or config.load_in_8bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=config.load_in_4bit,
            load_in_8bit=config.load_in_8bit,
            bnb_4bit_compute_dtype=dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()

    total_layers = int(getattr(hf_config, "num_hidden_layers", 48))
    tracker = LoopMetricsTracker(total_layers=total_layers)
    configure_ouro_loops(model, config=config, tracker=tracker)
    return model, tokenizer, tracker
