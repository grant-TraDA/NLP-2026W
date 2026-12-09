"""Training-free mid-stack looping wrapper for Qwen3-4B (and Qwen2-compatible architectures)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import LoopConfig
from src.utils.metrics_tracker import LoopMetricsTracker


def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Extract the `nn.ModuleList` of decoder layers from a CausalLM or base Transformer model."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(
        f"Could not find `.model.layers` or `.layers` on model of type {type(model).__name__}."
    )


class LoopedMidBlock(nn.Module):
    """Wraps a contiguous slice of Transformer layers `L_a ... L_b` and executes them iteratively.

    Placed at index `layer_start` of `model.model.layers`, while indices `layer_start + 1 .. layer_end`
    are replaced with `_LoopedBypassLayer` pass-through modules so the host `Qwen3Model.forward`
    remains completely unmodified and version-agnostic.
    """

    def __init__(
        self,
        block_layers: List[nn.Module],
        config: LoopConfig,
        total_layers: int,
        tracker: Optional[LoopMetricsTracker] = None,
    ) -> None:
        super().__init__()
        self.block_layers = nn.ModuleList(block_layers)
        self._primary_layer = block_layers[0]
        self.config = config
        self.total_layers = total_layers
        self.tracker = tracker
        self.last_was_tuple: bool = False
        self.last_tuple_tail: Tuple[Any, ...] = ()

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            # Delegate attribute lookups (e.g., `attention_type`, `self_attn`, `layer_idx`)
            # to the first underlying Qwen3DecoderLayer.
            block = self.__dict__.get("_modules", {}).get("block_layers")
            if block is not None and len(block) > 0:
                return getattr(block[0], name)
            raise

    @staticmethod
    def _has_kv_cache(kwargs: Dict[str, Any]) -> bool:
        return (
            kwargs.get("past_key_value") is not None
            or kwargs.get("past_key_values") is not None
        )

    def _run_subblock_once(
        self,
        hidden_states: torch.Tensor,
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
        write_kv: bool,
    ) -> Tuple[torch.Tensor, bool, Tuple[Any, ...]]:
        """Run `L_a ... L_b` sequentially once.

        When `write_kv=False` (intermediate loop steps k < K-1), `past_key_value(s)` and `use_cache`
        are suppressed so `DynamicCache` is not polluted with duplicate tokens.
        """
        call_kwargs = dict(kwargs)
        if not write_kv:
            if "past_key_value" in call_kwargs:
                call_kwargs["past_key_value"] = None
            if "past_key_values" in call_kwargs:
                call_kwargs["past_key_values"] = None
            if "use_cache" in call_kwargs:
                call_kwargs["use_cache"] = False

        h = hidden_states
        was_tuple = False
        tuple_tail: Tuple[Any, ...] = ()

        for layer in self.block_layers:
            out = layer(h, *args, **call_kwargs)
            if isinstance(out, tuple):
                h = out[0]
                tuple_tail = out[1:]
                was_tuple = True
            else:
                h = out
                was_tuple = False

        return h, was_tuple, tuple_tail

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        seq_len = hidden_states.shape[1]
        k_target = self.config.num_loops
        layer_range_str = f"[{self.config.layer_start}, {self.config.layer_end}]"

        # Bypass extra loops if K == 1 or during single-token autoregressive decoding in prefill_only mode
        if k_target <= 1 or (self.config.prefill_only and seq_len == 1):
            out_h, was_tuple, tuple_tail = self._run_subblock_once(
                hidden_states, args, kwargs, write_kv=True
            )
            self.last_was_tuple = was_tuple
            self.last_tuple_tail = tuple_tail

            if self.tracker is not None and (seq_len > 1 or k_target <= 1):
                self.tracker.record_loop_execution(
                    configured_loops=k_target,
                    actual_loops=1,
                    rel_deltas=[],
                    early_stopped=False,
                    effective_depth=self.config.compute_effective_depth(self.total_layers, actual_loops=1),
                    mode=self.config.mode,
                    layer_range=layer_range_str,
                )
            return (out_h, *tuple_tail) if was_tuple else out_h

        x = hidden_states
        mode = self.config.mode
        alpha = 1.0 / float(k_target)
        rel_deltas: List[float] = []
        actual_loops = k_target
        early_stopped = False
        was_tuple = False
        tuple_tail: Tuple[Any, ...] = ()

        if mode == "uniform_avg":
            accum_x = x.float().clone()
            num_accum = 1
        else:
            accum_x = None
            num_accum = 0

        for k in range(k_target):
            is_last_step = k == (k_target - 1)
            x_input_for_step = x

            g_x, was_tuple, tuple_tail = self._run_subblock_once(
                x_input_for_step, args, kwargs, write_kv=is_last_step
            )

            if mode == "damped_euler":
                # Eq. (1) in SOTA/main.tex: x_{k+1} = (1 - 1/K) * x_k + (1/K) * g(x_k)
                x_next = ((1.0 - alpha) * x.float() + alpha * g_x.float()).to(x.dtype)
            else:
                # Naive and uniform_avg both advance trajectory via g(x_k)
                x_next = g_x

            diff_norm = torch.linalg.vector_norm(x_next.float() - x.float(), ord=2, dim=-1)
            prev_norm = torch.linalg.vector_norm(x.float(), ord=2, dim=-1).clamp(min=1e-8)
            rel_delta = float((diff_norm / prev_norm).mean().item())
            rel_deltas.append(rel_delta)

            x = x_next
            if mode == "uniform_avg" and accum_x is not None:
                accum_x = accum_x + x.float()
                num_accum += 1

            if (
                self.config.halt_eps is not None
                and rel_delta < self.config.halt_eps
                and not is_last_step
            ):
                actual_loops = k + 1
                early_stopped = True
                # Populate canonical KV cache once before exiting early if caching is active
                if self._has_kv_cache(kwargs):
                    _, was_tuple, tuple_tail = self._run_subblock_once(
                        x_input_for_step, args, kwargs, write_kv=True
                    )
                break

        if mode == "uniform_avg" and accum_x is not None:
            x_out = (accum_x / float(num_accum)).to(hidden_states.dtype)
        else:
            x_out = x

        self.last_was_tuple = was_tuple
        self.last_tuple_tail = tuple_tail

        if self.tracker is not None:
            self.tracker.record_loop_execution(
                configured_loops=k_target,
                actual_loops=actual_loops,
                rel_deltas=rel_deltas,
                early_stopped=early_stopped,
                effective_depth=self.config.compute_effective_depth(
                    self.total_layers, actual_loops=actual_loops
                ),
                mode=mode,
                layer_range=layer_range_str,
            )

        return (x_out, *tuple_tail) if was_tuple else x_out


class _LoopedBypassLayer(nn.Module):
    """Identity placeholder for layers `layer_start + 1 .. layer_end` already executed by `LoopedMidBlock`."""

    def __init__(self, original_layer: nn.Module, head_wrapper: LoopedMidBlock) -> None:
        super().__init__()
        self._primary_layer = original_layer
        self._head_wrapper = head_wrapper

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            primary = self.__dict__.get("_modules", {}).get("_primary_layer")
            if primary is not None:
                return getattr(primary, name)
            raise

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if self._head_wrapper.last_was_tuple:
            return (hidden_states, *self._head_wrapper.last_tuple_tail)
        return hidden_states


def unwrap_qwen_loop(model: nn.Module) -> nn.Module:
    """Restore original unlooped decoder layers if `model` was previously wrapped."""
    orig_layers: Optional[List[nn.Module]] = getattr(model, "_original_decoder_layers", None)
    if orig_layers is not None:
        layers = _get_decoder_layers(model)
        for idx, orig_layer in enumerate(orig_layers):
            layers[idx] = orig_layer
    return model


def apply_qwen_loop_wrapper(
    model: nn.Module,
    config: LoopConfig,
    tracker: Optional[LoopMetricsTracker] = None,
) -> nn.Module:
    """Apply or update the mid-stack looping wrapper in-place on a Qwen3/Qwen2 model.

    Can be called repeatedly with new `LoopConfig` objects without reloading weights from disk.
    """
    unwrap_qwen_loop(model)
    layers = _get_decoder_layers(model)
    total_layers = len(layers)

    if not hasattr(model, "_original_decoder_layers"):
        setattr(model, "_original_decoder_layers", [ layers[i] for i in range(total_layers) ])

    orig_layers: List[nn.Module] = getattr(model, "_original_decoder_layers")

    if config.layer_end >= total_layers:
        raise ValueError(
            f"layer_end={config.layer_end} exceeds model depth ({total_layers} layers: 0..{total_layers - 1})."
        )

    if tracker is not None:
        tracker.total_layers = total_layers

    subblock = [orig_layers[i] for i in range(config.layer_start, config.layer_end + 1)]
    head_wrapper = LoopedMidBlock(
        block_layers=subblock,
        config=config,
        total_layers=total_layers,
        tracker=tracker,
    )

    layers[config.layer_start] = head_wrapper
    for idx in range(config.layer_start + 1, config.layer_end + 1):
        layers[idx] = _LoopedBypassLayer(orig_layers[idx], head_wrapper)

    setattr(model, "_loop_config", config)
    setattr(model, "_loop_tracker", tracker)
    return model


def load_qwen_looped_model(
    config: LoopConfig,
) -> Tuple[nn.Module, Any, LoopMetricsTracker]:
    """Load `Qwen/Qwen3-4B` from Hugging Face and attach the mid-stack loop wrapper."""
    model_id = config.model_name_or_path or "Qwen/Qwen3-4B"
    dtype = config.resolve_torch_dtype()

    load_kwargs: Dict[str, Any] = {
        "device_map": config.device_map,
        "torch_dtype": dtype,
    }
    revision_kwargs = {"revision": config.model_revision} if config.model_revision else {}
    if config.load_in_4bit or config.load_in_8bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=config.load_in_4bit,
            load_in_8bit=config.load_in_8bit,
            bnb_4bit_compute_dtype=dtype,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_id, **revision_kwargs)
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs, **revision_kwargs)
    model.eval()

    total_layers = len(_get_decoder_layers(model))
    tracker = LoopMetricsTracker(total_layers=total_layers)
    apply_qwen_loop_wrapper(model, config=config, tracker=tracker)
    return model, tokenizer, tracker
