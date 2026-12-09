"""Unit tests for the training-free Qwen3 mid-stack looping wrapper and native model adapters."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple
import torch
from torch import nn

# Ensure project root is on sys.path when running this file directly (e.g. from VS Code)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LoopConfig
from src.models import (
    LoopedModelBundle,
    apply_qwen_loop_wrapper,
    configure_huginn_loops,
    configure_ouro_loops,
    reconfigure_loop,
    unwrap_qwen_loop,
)
from src.utils.metrics_tracker import LoopMetricsTracker


class DummyKVCache:
    """Simulates Hugging Face `DynamicCache` by appending keys/values along sequence dimension."""

    def __init__(self, num_layers: int) -> None:
        self.key_cache: List[Optional[torch.Tensor]] = [None] * num_layers

    def update(self, layer_idx: int, k: torch.Tensor) -> None:
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = k.clone()
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], k], dim=1)


class ToyQwenDecoderLayer(nn.Module):
    """Lightweight decoder layer mimicking `Qwen3DecoderLayer` forward signature and KV caching."""

    def __init__(self, hidden_size: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attention_type = "full_attention"
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.proj.weight)
        with torch.no_grad():
            self.proj.weight.mul_(0.15)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[DummyKVCache] = None,
        use_cache: Optional[bool] = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        if use_cache and past_key_value is not None:
            past_key_value.update(self.layer_idx, hidden_states)
        return hidden_states + torch.tanh(self.proj(hidden_states))


class ToyQwenForCausalLM(nn.Module):
    """Synthetic 36-layer model with `.model.layers` matching `Qwen3ForCausalLM` structure."""

    def __init__(self, num_layers: int = 36, hidden_size: int = 16, vocab_size: int = 64) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=num_layers, hidden_size=hidden_size)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        layers = nn.ModuleList([ToyQwenDecoderLayer(hidden_size, i) for i in range(num_layers)])
        self.model = SimpleNamespace(layers=layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.LongTensor,
        past_key_value: Optional[DummyKVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[DummyKVCache]]:
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h, past_key_value=past_key_value, use_cache=use_cache)
        logits = self.lm_head(h)
        return logits, past_key_value


def test_k1_matches_unmodified_baseline() -> None:
    torch.manual_seed(42)
    model = ToyQwenForCausalLM(num_layers=36, hidden_size=16)
    model.eval()
    input_ids = torch.tensor([[1, 5, 9, 12, 3]])

    with torch.no_grad():
        ref_logits, _ = model(input_ids)

    cfg = LoopConfig(model_type="qwen3", num_loops=1, layer_start=15, layer_end=18)
    tracker = LoopMetricsTracker(total_layers=36)
    apply_qwen_loop_wrapper(model, cfg, tracker)

    with torch.no_grad():
        loop_logits, _ = model(input_ids)

    assert torch.allclose(ref_logits, loop_logits, atol=1e-6), "K=1 output must match unmodified model!"


def test_kv_cache_written_only_once_on_final_loop() -> None:
    torch.manual_seed(7)
    model = ToyQwenForCausalLM(num_layers=36, hidden_size=16)
    model.eval()
    seq_len = 6
    input_ids = torch.randint(0, 30, (1, seq_len))

    cfg = LoopConfig(
        model_type="qwen3",
        num_loops=4,
        layer_start=15,
        layer_end=18,
        mode="damped_euler",
        prefill_only=True,
    )
    tracker = LoopMetricsTracker(total_layers=36)
    apply_qwen_loop_wrapper(model, cfg, tracker)

    cache = DummyKVCache(num_layers=36)
    with tracker.track_step(input_tokens=seq_len) as stats:
        with torch.no_grad():
            model(input_ids, past_key_value=cache, use_cache=True)

    # Every layer (including looped layers 15..18) must have cached exactly `seq_len` tokens, NOT 4 * seq_len
    for idx in range(36):
        cached = cache.key_cache[idx]
        assert cached is not None, f"Layer {idx} missing KV cache entry"
        assert cached.shape[1] == seq_len, (
            f"Layer {idx} cached {cached.shape[1]} tokens instead of {seq_len}!"
        )

    assert stats.actual_loops == 4
    assert stats.effective_depth == 36 + (4 - 1) * 4  # 48
    assert len(stats.rel_deltas) == 4


def test_modes_and_in_place_reconfiguration() -> None:
    torch.manual_seed(99)
    model = ToyQwenForCausalLM(num_layers=36, hidden_size=16)
    model.eval()
    input_ids = torch.randint(0, 30, (1, 5))

    cfg = LoopConfig(model_type="qwen3", num_loops=4, preset_block="middle", mode="naive")
    tracker = LoopMetricsTracker(total_layers=36)
    apply_qwen_loop_wrapper(model, cfg, tracker)
    bundle = LoopedModelBundle(model=model, tokenizer=None, config=cfg, tracker=tracker)

    with torch.no_grad():
        logits_naive, _ = model(input_ids)

    reconfigure_loop(bundle, mode="damped_euler", num_loops=4)
    with torch.no_grad():
        logits_euler, _ = model(input_ids)

    reconfigure_loop(bundle, mode="uniform_avg", preset_block="early", num_loops=3)
    with torch.no_grad():
        logits_avg, _ = model(input_ids)

    assert not torch.allclose(logits_naive, logits_euler), "Naive and Damped Euler should produce distinct states"
    assert not torch.allclose(logits_euler, logits_avg), "Different modes/blocks should produce distinct states"
    assert bundle.config.layer_start == 3 and bundle.config.layer_end == 6

    unwrap_qwen_loop(model)
    assert isinstance(model.model.layers[15], ToyQwenDecoderLayer)


def test_adaptive_early_exit_halting() -> None:
    torch.manual_seed(123)
    model = ToyQwenForCausalLM(num_layers=36, hidden_size=16)
    model.eval()
    input_ids = torch.randint(0, 30, (1, 4))

    # Set a high halt_eps so it halts immediately after the first loop step (k=0 -> actual_loops=1)
    cfg = LoopConfig(
        model_type="qwen3",
        num_loops=8,
        layer_start=15,
        layer_end=18,
        mode="damped_euler",
        halt_eps=10.0,
    )
    tracker = LoopMetricsTracker(total_layers=36)
    apply_qwen_loop_wrapper(model, cfg, tracker)

    cache = DummyKVCache(num_layers=36)
    with tracker.track_step(input_tokens=4) as stats:
        with torch.no_grad():
            model(input_ids, past_key_value=cache, use_cache=True)

    assert stats.early_stopped is True
    assert stats.actual_loops == 1
    assert stats.effective_depth == 36.0
    # Verify KV cache was still written on early exit
    for idx in range(15, 19):
        assert cache.key_cache[idx] is not None and cache.key_cache[idx].shape[1] == 4


def test_huginn_and_ouro_adapters() -> None:
    class MockHuginn(nn.Module):
        def forward(self, x: torch.Tensor, num_steps: int = 1) -> int:
            return num_steps

        def generate(self, x: torch.Tensor, num_steps: int = 1) -> int:
            return num_steps

    h_model = MockHuginn()
    h_cfg = LoopConfig(model_type="huginn", num_loops=16)
    h_tracker = LoopMetricsTracker(total_layers=8)
    configure_huginn_loops(h_model, h_cfg, h_tracker)
    assert h_model.forward(torch.zeros(1, 2)) == 16
    assert h_model.generate(torch.zeros(1, 2)) == 16
    assert h_cfg.compute_effective_depth(8) == 2 + 4 * 16 + 2

    class MockOuro(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                num_hidden_layers=48, total_ut_steps=4, early_exit_threshold=1.0
            )

        def forward(self, x: torch.Tensor) -> Tuple[int, float]:
            return self.config.total_ut_steps, self.config.early_exit_threshold

    o_model = MockOuro()
    o_cfg = LoopConfig(model_type="ouro", num_loops=3, ouro_exit_threshold=0.85)
    o_tracker = LoopMetricsTracker(total_layers=48)
    configure_ouro_loops(o_model, o_cfg, o_tracker)
    assert o_model.forward(torch.zeros(1, 2)) == (3, 0.85)
    assert o_cfg.compute_effective_depth(48) == 48 * 3


if __name__ == "__main__":
    test_k1_matches_unmodified_baseline()
    test_kv_cache_written_only_once_on_final_loop()
    test_modes_and_in_place_reconfiguration()
    test_adaptive_early_exit_halting()
    test_huginn_and_ouro_adapters()
    print("All Qwen3 wrapper and native recurrent adapter unit tests passed successfully!")
