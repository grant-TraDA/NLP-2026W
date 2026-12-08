"""Provenance helpers: git commit, file checksums, package versions and hardware description."""

import hashlib
import os
import platform
import subprocess
import sys
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from emnlp_audit import paths


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    """Commit hash of HEAD and whether tracked files have uncommitted changes."""
    def _run(*args):
        try:
            return subprocess.run(
                ["git", *args], cwd=paths.REPO_ROOT, capture_output=True, text=True, timeout=10
            ).stdout.strip()
        except Exception:
            return ""

    commit = _run("rev-parse", "HEAD")
    dirty = bool(_run("status", "--porcelain", "--untracked-files=no"))
    return {"git_commit": commit or "unknown", "git_dirty": dirty}


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


@lru_cache(maxsize=1)
def hardware_info() -> dict:
    """CPU model, core count, RAM, OS and Python version of the machine running the pipeline."""
    system = platform.system()
    cpu_model, ram_bytes = platform.processor() or "", None
    if system == "Darwin":
        cpu_model = _sysctl("machdep.cpu.brand_string") or cpu_model
        mem = _sysctl("hw.memsize")
        ram_bytes = int(mem) if mem.isdigit() else None
        physical = _sysctl("hw.physicalcpu")
    elif system == "Linux":
        physical = ""
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal"):
                    ram_bytes = int(line.split()[1]) * 1024
                    break
        except OSError:
            pass
    else:
        physical = ""
    return {
        "cpu_model": cpu_model or "unknown",
        "logical_cores": os.cpu_count(),
        "physical_cores": int(physical) if str(physical).isdigit() else None,
        "ram_gb": round(ram_bytes / 1024**3, 1) if ram_bytes else None,
        "os": f"{system} {platform.release()} ({platform.machine()})",
        "os_version": platform.platform(),
        "python": sys.version.split()[0],
        "gpu": "none used (no training stage; LLM inference runs remotely via OpenRouter)",
    }
