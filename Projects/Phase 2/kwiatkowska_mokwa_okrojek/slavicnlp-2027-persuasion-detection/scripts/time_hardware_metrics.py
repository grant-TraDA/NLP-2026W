import gc
import json
import os
import platform
import time
from pathlib import Path

import pandas as pd
import psutil
import torch


def get_hardware_info() -> dict:
    mem = psutil.virtual_memory()
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "cpu_model": platform.processor() or "Unknown",
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(mem.total / (1024 ** 3), 2),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only",
        "gpu_vram_total_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            if torch.cuda.is_available() else 0.0
        ),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_nodelist": os.environ.get("SLURM_NODELIST"),
    }
    return info


class RuntimeLogger:

    def __init__(self, output_dir: Path, run_name: str = "experiment"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.metrics_file = self.output_dir / "runtime_metrics.csv"
        self.hardware_file = self.output_dir / "hardware_info.json"
        self.records = []

        self.hw_info = get_hardware_info()
        with open(self.hardware_file, "w", encoding="utf-8") as f:
            json.dump(self.hw_info, f, indent=2, ensure_ascii=False)

    def measure(self, phase: str, model_label: str, num_samples: int = 0, extra: dict = None):
        return _ResourceContext(
            logger=self,
            phase=phase,
            model_label=model_label,
            num_samples=num_samples,
            extra=extra or {}
        )

    def _add_record(self, record: dict):
        self.records.append(record)
        df = pd.DataFrame(self.records)
        df.to_csv(self.metrics_file, index=False)


class _ResourceContext:
    def __init__(self, logger: RuntimeLogger, phase: str, model_label: str, num_samples: int, extra: dict):
        self.logger = logger
        self.phase = phase
        self.model_label = model_label
        self.num_samples = num_samples
        self.extra = extra
        self.process = psutil.Process(os.getpid())

    def __enter__(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.vram_before = torch.cuda.memory_allocated()
        else:
            self.vram_before = 0

        self.ram_before = self.process.memory_info().rss
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_sec = time.perf_counter() - self.start_time

        ram_after = self.process.memory_info().rss
        ram_rss_mb = ram_after / (1024 ** 2)
        ram_delta_mb = (ram_after - self.ram_before) / (1024 ** 2)

        if torch.cuda.is_available():
            vram_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            vram_delta_mb = (torch.cuda.max_memory_allocated() - self.vram_before) / (1024 ** 2)
        else:
            vram_peak_mb = 0.0
            vram_delta_mb = 0.0

        throughput = (self.num_samples / elapsed_sec) if (self.num_samples > 0 and elapsed_sec > 0) else None

        record = {
            "Run": self.logger.run_name,
            "Phase": self.phase,  # np. "train", "inference_valid", "inference_test"
            "Model": self.model_label,
            "Num_Samples": self.num_samples,
            "Time_Sec": round(elapsed_sec, 4),
            "Throughput_Samples_Per_Sec": round(throughput, 2) if throughput is not None else None,
            "RAM_Process_RSS_MB": round(ram_rss_mb, 2),
            "RAM_Delta_MB": round(ram_delta_mb, 2),
            "VRAM_Peak_MB": round(vram_peak_mb, 2),
            "VRAM_Delta_MB": round(vram_delta_mb, 2),
            "Device": self.logger.hw_info["gpu_name"],
            "CPU": self.logger.hw_info["cpu_model"],
        }
        record.update(self.extra)
        self.logger._add_record(record)
