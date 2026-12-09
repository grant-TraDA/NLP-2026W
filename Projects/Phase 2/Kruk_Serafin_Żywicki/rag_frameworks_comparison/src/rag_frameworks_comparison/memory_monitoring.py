import json
import os
import threading
from pathlib import Path

import psutil

from rag_frameworks_comparison.config import RESULTS_PATH


def get_memory_usage() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024**2


class MemoryMonitor:
    def __init__(self, interval: float = 0.01):
        self.interval = interval
        self.samples: list[float] = []
        self.stop_event = threading.Event()
        self.thread = None

    def _monitor(self):
        while not self.stop_event.is_set():
            self.samples.append(get_memory_usage())
            self.stop_event.wait(self.interval)

    def start(self):
        self.samples = [get_memory_usage()]
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._monitor)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        self.samples.append(get_memory_usage())

    def get_peak(self) -> float:
        return max(self.samples)

    def get_results(self) -> dict[str, float]:
        return {
            "memory_before_mib": self.samples[0],
            "memory_peak_mib": self.get_peak(),
            "memory_after_mib": self.samples[-1],
            "memory_peak_increase_mib": (
                self.get_peak() - self.samples[0]
            ),
        }

def save_resource_metrics(
    dataset: str,
    mode: str,
    name: str,
    init_s: float,
    init_monitor: MemoryMonitor,
    retrieval_monitor: MemoryMonitor,
):
    results = {
        "initialization_time_s": init_s,
        "initialization_memory": init_monitor.get_results(),
        "retrieval_memory": retrieval_monitor.get_results(),
    }

    output_dir = Path(RESULTS_PATH) / dataset / mode
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{name}_resources.json"

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
