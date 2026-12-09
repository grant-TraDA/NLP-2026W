"""Configuration dataclasses and presets for Looped Transformer experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple
import torch

ModelType = Literal["qwen3", "huginn", "ouro"]
LoopMode = Literal["naive", "damped_euler", "uniform_avg"]
PresetBlock = Literal["early", "middle", "late"]

DEFAULT_MODEL_IDS: Dict[str, str] = {
    "qwen3": "Qwen/Qwen3-4B",
    "huginn": "tomg-group-umd/huginn-0125",
    "ouro": "ByteDance/Ouro-2.6B",
}

# Predefined 4-layer contiguous windows (W=4) for Qwen3-4B (36 layers: L0..L35)
# Reference: SOTA/main.tex Section "Model selection and experimental configurations"
PRESET_LAYER_BLOCKS: Dict[str, Tuple[int, int]] = {
    "early": (3, 6),
    "middle": (15, 18),
    "late": (28, 31),
}


@dataclass
class LoopConfig:
    """Unified configuration for native and training-free looped Transformer models.

    Attributes:
        model_type: Architecture family ("qwen3", "huginn", or "ouro").
        model_name_or_path: Hugging Face Hub ID or local path. If None, uses default for model_type.
        num_loops: Number of loop iterations (K for Qwen3, r/num_steps for Huginn, T/total_ut_steps for Ouro).
        layer_start: Inclusive start layer index for Qwen3 mid-block looping.
        layer_end: Inclusive end layer index for Qwen3 mid-block looping.
        preset_block: Optional named preset ("early" -> [3,6], "middle" -> [15,18], "late" -> [28,31]).
        mode: Trajectory stabilization method for Qwen3 ("naive", "damped_euler", "uniform_avg").
        prefill_only: If True (default), Qwen3 only loops during prompt prefill (seq_len > 1) and
            runs a single canonical pass during token-by-token decoding (bypass mode, zero KV overhead).
        halt_eps: Optional relative state-change threshold ||x_k - x_{k-1}||_2 / ||x_{k-1}||_2 < eps
            for adaptive early halting in Qwen3.
        ouro_exit_threshold: Q-Exit threshold for Ouro-2.6B (1.0 = run all loops; < 1.0 = dynamic early exit).
        torch_dtype: Weight precision ("bfloat16", "float16", or "float32").
        device_map: Device placement strategy passed to `from_pretrained` (e.g. "auto", "cuda", "cpu").
        load_in_4bit: Enable 4-bit NF4 quantization via bitsandbytes (useful on 12 GB VRAM).
        load_in_8bit: Enable 8-bit quantization via bitsandbytes.
        model_revision: Optional Hugging Face revision for the Qwen model and tokenizer.
    """

    model_type: ModelType = "qwen3"
    model_name_or_path: Optional[str] = None
    num_loops: int = 1
    layer_start: int = 15
    layer_end: int = 18
    preset_block: Optional[PresetBlock] = None
    mode: LoopMode = "damped_euler"
    prefill_only: bool = True
    halt_eps: Optional[float] = None
    ouro_exit_threshold: float = 1.0
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    model_revision: Optional[str] = None

    def __post_init__(self) -> None:
        if self.model_name_or_path is None:
            if self.model_type not in DEFAULT_MODEL_IDS:
                raise ValueError(
                    f"Unknown model_type '{self.model_type}'. Expected one of {list(DEFAULT_MODEL_IDS)}."
                )
            self.model_name_or_path = DEFAULT_MODEL_IDS[self.model_type]

        if self.preset_block is not None:
            if self.preset_block not in PRESET_LAYER_BLOCKS:
                raise ValueError(
                    f"Unknown preset_block '{self.preset_block}'. Expected one of {list(PRESET_LAYER_BLOCKS)}."
                )
            self.layer_start, self.layer_end = PRESET_LAYER_BLOCKS[self.preset_block]

        if self.num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {self.num_loops}.")

        if self.layer_start < 0 or self.layer_end < self.layer_start:
            raise ValueError(
                f"Invalid layer range [{self.layer_start}, {self.layer_end}]. "
                "Require 0 <= layer_start <= layer_end."
            )

        if self.mode not in ("naive", "damped_euler", "uniform_avg"):
            raise ValueError(f"Invalid mode '{self.mode}'. Expected 'naive', 'damped_euler', or 'uniform_avg'.")

    @property
    def window_size(self) -> int:
        """Number of layers W in the looped sub-block [layer_start, layer_end]."""
        return self.layer_end - self.layer_start + 1

    def resolve_torch_dtype(self) -> torch.dtype:
        """Map string dtype configuration to `torch.dtype`."""
        mapping = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        key = self.torch_dtype.lower()
        if key not in mapping:
            raise ValueError(f"Unsupported torch_dtype '{self.torch_dtype}'. Choose from {list(mapping)}.")
        return mapping[key]

    def compute_effective_depth(
        self,
        total_layers: int,
        actual_loops: Optional[float] = None,
    ) -> float:
        """Compute effective layer depth D_eff for accuracy-compute trade-off analysis.

        - Qwen3-4B (mid-stack block of size W): D_eff = N + (K_actual - 1) * W
        - Huginn-3.5B (2 prelude + 4 recurrent core + 2 coda): D_eff = 2 + 4 * r + 2
        - Ouro-2.6B (whole-stack LoopLM): D_eff = N * T_actual
        """
        k = float(actual_loops if actual_loops is not None else self.num_loops)
        if self.model_type == "qwen3":
            return float(total_layers) + (k - 1.0) * float(self.window_size)
        if self.model_type == "huginn":
            return 2.0 + 4.0 * k + 2.0
        if self.model_type == "ouro":
            return float(total_layers) * k
        return float(total_layers)
