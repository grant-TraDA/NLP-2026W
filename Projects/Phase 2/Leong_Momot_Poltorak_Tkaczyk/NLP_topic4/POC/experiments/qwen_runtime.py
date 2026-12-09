"""Start the pinned local Qwen pilot and run the paired S4/S3 experiment."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from document import PILOT_CACHE, PILOT_MANIFEST
from rules import QUESTIONS

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "models/qwen-s4"
BUILD = "b12907"
MODEL = "Qwen2.5-1.5B-Instruct-Q4_K_M"
MODEL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
QWEN_REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
QWEN_URL = f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/{QWEN_REVISION}/{MODEL_FILE}"
QWEN_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
ARCHIVE = f"llama-{BUILD}-bin-ubuntu-x64.tar.gz"
ARCHIVE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{ARCHIVE}"
ARCHIVE_SHA256 = "3e42d92934115da7d8547388f0b9845cbc39a93880c1c10bbed69b24941b3526"
CONTEXT = 32768
DEFAULT_THREADS = 6
DEFAULT_STRIDE = 90


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_asset(path, url, expected_digest):
    if path.exists():
        if file_digest(path) != expected_digest:
            raise ValueError(f"{path} does not match the pinned SHA-256. Move it aside and rerun.")
        return path
    print(f"Downloading {path.name} to {path.parent}", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        download = Path(stage) / path.name
        with urlopen(url, timeout=120) as response, download.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if file_digest(download) != expected_digest:
            raise ValueError(f"Downloaded {path.name} does not match the pinned SHA-256")
        download.replace(path)
    return path


def prepare_runtime(server_bin=None):
    if server_bin is None and (platform.system(), platform.machine()) not in {
        ("Linux", "x86_64"), ("Linux", "AMD64")
    }:
        raise ValueError("Automatic server setup supports Linux x86-64. Pass --server-bin for another platform.")
    CACHE.mkdir(parents=True, exist_ok=True)
    if server_bin is None:
        install = CACHE / f"llama-{BUILD}"
        server_bin = install / "llama-server"
        if not server_bin.is_file():
            archive = verified_asset(CACHE / ARCHIVE, ARCHIVE_URL, ARCHIVE_SHA256)
            with tempfile.TemporaryDirectory(dir=CACHE) as stage:
                subprocess.run(["tar", "-xzf", str(archive), "-C", stage], check=True)
                try:
                    (Path(stage) / install.name).rename(install)
                except OSError:
                    if not server_bin.is_file():
                        raise
    server_bin = server_bin.resolve()
    version = subprocess.run([str(server_bin), "--version"], check=True, capture_output=True, text=True)
    version_text = (version.stdout + version.stderr).strip()
    if not version_text:
        raise ValueError(f"No version output from {server_bin}")
    model_path = verified_asset(CACHE / MODEL_FILE, QWEN_URL, QWEN_SHA256)
    return server_bin, model_path, version_text


@contextmanager
def local_qwen(log_path, *, server_bin=None, threads=DEFAULT_THREADS):
    binary, model_path, version = prepare_runtime(server_bin)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [
        str(binary), "--model", str(model_path), "--alias", MODEL, "--host", "127.0.0.1",
        "--port", str(port), "--ctx-size", str(CONTEXT), "--parallel", "1",
        "--threads", str(threads), "--threads-batch", str(threads), "--n-gpu-layers", "0",
        "--no-context-shift",
    ]
    address = f"http://127.0.0.1:{port}"
    runtime = json.dumps({
        "server": version, "context_tokens": CONTEXT, "threads": threads, "slots": 1,
        "context_shift": False, "device": f"CPU {platform.machine()}",
        "model_revision": QWEN_REVISION, "gguf_sha256": QWEN_SHA256,
        "quantization": "Q4_K_M",
    })
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    with urlopen(f"{address}/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok" and process.poll() is None:
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"Qwen server did not start. See {log_path}")
            yield f"{address}/v1/chat/completions", runtime
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=PILOT_MANIFEST)
    parser.add_argument("--cache-root", type=Path, default=PILOT_CACHE)
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--criterion", choices=QUESTIONS, action="append", default=[])
    parser.add_argument("--method", choices=("s4", "s3-bm25"), action="append")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--server-bin", type=Path, help="Use an already installed llama-server supporting JSON schema")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--passage-stride", type=int, choices=(70, 90), default=DEFAULT_STRIDE)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        parser.error("Choose a new output directory and a positive thread count")
    try:
        log_path = args.output.with_name(f"{args.output.name}.server.log")
        with local_qwen(log_path, server_bin=args.server_bin, threads=args.threads) as (endpoint, runtime):
            command = [
                sys.executable, str(ROOT / "run.py"), "--paired-rubric", "--llm-url", endpoint,
                "--llm-model", MODEL, "--llm-runtime", runtime,
                "--llm-seed", str(args.seed), "--llm-temperature", str(args.temperature),
                "--llm-context-limit", str(CONTEXT),
                "--output", str(args.output), "--manifest", str(args.manifest),
                "--cache-root", str(args.cache_root), "--passage-stride", str(args.passage_stride),
            ]
            for flag, values in (("--method", args.method or ("s4", "s3-bm25")),
                                 ("--paper-id", args.paper_id), ("--criterion", args.criterion)):
                for value in values:
                    command.extend([flag, value])
            return subprocess.run(command).returncode
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
