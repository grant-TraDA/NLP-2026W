"""Metrics tracker for recording inference latency, VRAM, token counts, and loop convergence."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import time
from typing import Any, Dict, Generator, List, Optional
import torch


@dataclass
class StepStats:
    """Telemetry captured during a single forward or generation call."""

    configured_loops: int = 1
    actual_loops: int = 1
    early_stopped: bool = False
    rel_deltas: List[float] = field(default_factory=list)
    effective_depth: float = 0.0
    latency_sec: float = 0.0
    peak_vram_mb: float = 0.0
    input_tokens: int = 0
    generated_tokens: int = 0
    mode: str = "damped_euler"
    layer_range: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LoopMetricsTracker:
    """Collects per-pass loop convergence diagnostics and hardware cost metrics."""

    def __init__(self, total_layers: int = 36) -> None:
        self.total_layers: int = total_layers
        self.history: List[StepStats] = []
        self._current_pass_loops: List[int] = []
        self._current_pass_deltas: List[List[float]] = []
        self._current_early_stops: List[bool] = []
        self._last_mode: str = "damped_euler"
        self._last_layer_range: str = ""
        self._last_configured_loops: int = 1
        self._last_effective_depth: float = float(total_layers)

    def reset_current_pass(self) -> None:
        """Clear intermediate buffers before a new forward/generate run."""
        self._current_pass_loops.clear()
        self._current_pass_deltas.clear()
        self._current_early_stops.clear()

    def record_loop_execution(
        self,
        configured_loops: int,
        actual_loops: int,
        rel_deltas: List[float],
        early_stopped: bool,
        effective_depth: float,
        mode: str,
        layer_range: str,
    ) -> None:
        """Called by the loop wrapper whenever the looped block executes."""
        self._current_pass_loops.append(actual_loops)
        self._current_pass_deltas.append(list(rel_deltas))
        self._current_early_stops.append(early_stopped)
        self._last_configured_loops = configured_loops
        self._last_effective_depth = effective_depth
        self._last_mode = mode
        self._last_layer_range = layer_range

    @contextmanager
    def track_step(
        self,
        input_tokens: int = 0,
        generated_tokens: int = 0,
        *,
        device: Optional[torch.device] = None,
    ) -> Generator[StepStats, None, None]:
        """Context manager to measure wall-clock latency, peak GPU memory, and loop trajectories."""
        self.reset_current_pass()
        track_cuda = torch.cuda.is_available() if device is None else device.type == "cuda"
        if track_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        stats = StepStats(input_tokens=input_tokens, generated_tokens=generated_tokens)
        t0 = time.perf_counter()
        try:
            yield stats
        finally:
            if track_cuda:
                torch.cuda.synchronize(device)
                stats.peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            stats.latency_sec = time.perf_counter() - t0
            stats.configured_loops = self._last_configured_loops
            stats.mode = self._last_mode
            stats.layer_range = self._last_layer_range
            stats.effective_depth = self._last_effective_depth

            if self._current_pass_loops:
                # Take the prefill pass (first invocation) as the primary loop telemetry
                stats.actual_loops = self._current_pass_loops[0]
                stats.rel_deltas = self._current_pass_deltas[0]
                stats.early_stopped = any(self._current_early_stops)
            else:
                stats.actual_loops = self._last_configured_loops
                stats.rel_deltas = []
                stats.early_stopped = False

            self.history.append(stats)

    def get_last_stats(self) -> Optional[StepStats]:
        """Return telemetry from the most recent `track_step` block, or None if empty."""
        return self.history[-1] if self.history else None
