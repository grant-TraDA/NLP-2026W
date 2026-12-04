"""Run one model over its request file. One process per model (frees GPU memory between models).

  python infer.py --run-dir RUN --model qwen [--backend vllm|mock]

Writes (append-only, resumable: finished request_ids are skipped on restart)
  RUN/raw/<model>.jsonl              one row per call: request fields + output, tokens, finish reason
  RUN/logs/<model>/timing.jsonl      one row per batch: wall-clock, n, tokens, method
  RUN/logs/<model>/vram_trace.csv    nvidia-smi sample every second (memory, utilisation per GPU)
  RUN/logs/<model>/ram_trace.csv     host RAM sample every second (system used, process-tree RSS)
  RUN/logs/<model>/env.json          hardware, library versions, model revision, load time, seeds
"""
import argparse
import base64
import csv
import hashlib
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import threading
import time

from common import (append_jsonl, load_config, read_jsonl, repo_path, seed_everything, write_json)

OUT_FIELDS = ["output", "finish_reason", "n_prompt_tokens", "n_output_tokens", "batch_id", "batch_seconds",
              "batch_size", "t_done"]


# ---------------------------------------------------------------- monitoring
class GpuMonitor(threading.Thread):
    """Samples nvidia-smi once per second into a CSV (peak VRAM is measured, not estimated)."""

    def __init__(self, path, interval=1.0):
        super().__init__(daemon=True)
        self.path, self.interval, self.stop_flag = path, interval, threading.Event()
        self.tag = "start"
        self.available = shutil.which("nvidia-smi") is not None

    def run(self):
        if not self.available:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["t", "tag", "gpu", "mem_used_mib", "mem_total_mib", "util_pct", "power_w"])
            while not self.stop_flag.is_set():
                try:
                    out = subprocess.run(
                        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
                         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
                    t = time.time()
                    for line in out.strip().splitlines():
                        w.writerow([f"{t:.2f}", self.tag] + [x.strip() for x in line.split(",")])
                    f.flush()
                except Exception:
                    pass
                self.stop_flag.wait(self.interval)

    def stop(self):
        self.stop_flag.set()


class RamMonitor(threading.Thread):
    """Samples host RAM once per second (system-wide used memory and the RSS of this process tree)."""

    def __init__(self, path, interval=1.0):
        super().__init__(daemon=True)
        self.path, self.interval, self.stop_flag = path, interval, threading.Event()
        self.tag = "start"
        try:
            import psutil
            self.psutil = psutil
        except ImportError:
            self.psutil = None

    def run(self):
        if self.psutil is None:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        new = not os.path.exists(self.path)
        me = self.psutil.Process()
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["t", "tag", "ram_used_mib", "ram_total_mib", "tree_rss_mib"])
            while not self.stop_flag.is_set():
                try:
                    vm = self.psutil.virtual_memory()
                    rss = me.memory_info().rss
                    for c in me.children(recursive=True):
                        try:
                            rss += c.memory_info().rss
                        except Exception:
                            pass
                    w.writerow([f"{time.time():.2f}", self.tag, (vm.total - vm.available) // 2**20,
                                vm.total // 2**20, rss // 2**20])
                    f.flush()
                except Exception:
                    pass
                self.stop_flag.wait(self.interval)

    def stop(self):
        self.stop_flag.set()


def environment():
    env = dict(python=sys.version, platform=platform.platform(), cpu_count=os.cpu_count())
    try:
        with open("/proc/meminfo") as f:
            env["ram_total_kb"] = int(f.readline().split()[1])
    except Exception:
        pass
    for mod in ["torch", "vllm", "transformers", "huggingface_hub", "PIL"]:
        try:
            env[f"{mod}_version"] = __import__(mod).__version__
        except Exception:
            env[f"{mod}_version"] = None
    try:
        import torch
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["torch_cuda"] = torch.version.cuda
            env["gpus"] = [dict(name=torch.cuda.get_device_name(i),
                                total_mib=torch.cuda.get_device_properties(i).total_memory // 2**20,
                                capability=".".join(map(str, torch.cuda.get_device_capability(i))))
                           for i in range(torch.cuda.device_count())]
    except Exception as e:
        env["torch_error"] = repr(e)
    if shutil.which("nvidia-smi"):
        env["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                            "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    for p in ["/tmp", "/kaggle/working"]:
        if os.path.exists(p):
            du = shutil.disk_usage(p)
            env[f"disk_free_gb[{p}]"] = round(du.free / 1e9, 1)
    return env


# ---------------------------------------------------------------- backends
def image_data_url(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


class VllmBackend:
    def __init__(self, mcfg, weights_dir, seed):
        os.environ.update({k: str(v) for k, v in (mcfg.get("env") or {}).items()})  # before vllm import
        from huggingface_hub import snapshot_download
        from vllm import LLM
        t0 = time.time()
        local = snapshot_download(mcfg["repo"], revision=mcfg["revision"], local_dir=weights_dir, max_workers=16)
        self.download_seconds = time.time() - t0
        self.text_only = mcfg.get("text_only", False)
        kw = dict(model=local, tokenizer=local, dtype=mcfg["dtype"], quantization=mcfg.get("quantization"),
                  tensor_parallel_size=mcfg["tensor_parallel_size"], max_model_len=mcfg["max_model_len"],
                  gpu_memory_utilization=mcfg["gpu_memory_utilization"], cpu_offload_gb=mcfg.get("cpu_offload_gb", 0),
                  max_num_seqs=mcfg["max_num_seqs"], trust_remote_code=mcfg.get("trust_remote_code", False),
                  seed=seed, enforce_eager=True,
                  enable_prefix_caching=False,   # no KV sharing between requests (same image, two questions)
                  limit_mm_per_prompt={"image": 0 if self.text_only else 1})
        if mcfg.get("mm_processor_kwargs"):
            kw["mm_processor_kwargs"] = mcfg["mm_processor_kwargs"]
        kw.update(mcfg.get("engine_kwargs") or {})
        self.llm_kwargs = {k: v for k, v in kw.items() if k not in ("model", "tokenizer")}
        self.llm_kwargs["env"] = mcfg.get("env") or {}
        t0 = time.time()
        self.llm = LLM(**kw)
        self.load_seconds = time.time() - t0

    def generate(self, reqs, image_root, max_tokens, temperature, seed):
        from vllm import SamplingParams
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)
        convs = []
        for r in reqs:
            content = [{"type": "text", "text": r["prompt"]}]
            if r.get("image") and not self.text_only:
                content.insert(0, {"type": "image_url",
                                   "image_url": {"url": image_data_url(os.path.join(image_root, r["image"]))}})
            convs.append([{"role": "user", "content": content}])
        outs = self.llm.chat(convs, sampling_params=sp, use_tqdm=False)
        return [dict(output=o.outputs[0].text, finish_reason=o.outputs[0].finish_reason,
                     n_prompt_tokens=len(o.prompt_token_ids or []), n_output_tokens=len(o.outputs[0].token_ids))
                for o in outs]


class MockBackend:
    """Deterministic fake outputs (seeded by request_id) to test parse -> grade -> analyse locally.
    Numbers produced from mock runs are meaningless and are labelled as such in the report."""
    download_seconds = load_seconds = 0.0
    llm_kwargs = {"backend": "mock"}

    def generate(self, reqs, image_root, max_tokens, temperature, seed):
        import misleaders
        res = []
        for r in reqs:
            rng = random.Random(int(hashlib.md5(f"{seed}|{r['request_id']}".encode()).hexdigest(), 16))
            m, aff = r["method"], r.get("label") == "affected"
            if m == "qa":
                wrong = rng.random() < (0.55 if aff and r["set"] == "misleading" else 0.2)
                out = (r.get("misleading_answer_ref") or "0") if wrong else r["gold"]
            elif m == "m0_detect":
                out = r["misleader"] if rng.random() < 0.6 else rng.choice(misleaders.IDS + ["none"] * 3)
            elif m in ("m1_plain", "m2_defect_aware"):
                out = "Yes" if rng.random() < (0.7 if aff else 0.4) else "No"
            elif m == "m3_cot":
                ans = "Yes" if rng.random() < (0.75 if aff else 0.35) else "No"
                d = r["misleader"] if rng.random() < 0.6 else rng.choice(misleaders.IDS)
                out = f"1. The chart shows {d}.\n2. ...\n3. ...\nDEFECTS: {d}\nANSWER: {ans}"
            elif m == "judge":
                g = re.search(r"Gold answer: (.*)", r["prompt"]).group(1).strip().lower()
                a = re.search(r"Model answer: (.*)", r["prompt"]).group(1).strip().lower()
                out = "CORRECT" if (g == a) != (rng.random() < 0.03) else "INCORRECT"
            else:
                out = ""
            res.append(dict(output=out, finish_reason="stop", n_prompt_tokens=len(r["prompt"].split()),
                            n_output_tokens=len(out.split())))
        return res


# ---------------------------------------------------------------- main loop
def run_requests(be, todo, out_path, log_dir, cfg, image_root, mon, label):
    """Batches never mix methods (one max_tokens per batch); outputs flushed after every batch."""
    bs = cfg["batch_size"]
    by_method = {}
    for r in todo:
        by_method.setdefault(r["method"], []).append(r)
    batch_id = len({r.get("batch_id") for r in read_jsonl(out_path)})
    gen_seconds = 0.0
    for method, rows in by_method.items():
        mon.tag = method
        if getattr(mon, "ram", None):
            mon.ram.tag = method
        max_tokens = cfg["decoding"]["max_tokens"][method]
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            t0 = time.time()
            outs = be.generate(chunk, image_root, max_tokens, cfg["decoding"]["temperature"], cfg["seed"])
            dt = time.time() - t0
            gen_seconds += dt
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            append_jsonl(out_path, [dict(r, **o, batch_id=batch_id, batch_seconds=round(dt, 3),
                                         batch_size=len(chunk), t_done=stamp) for r, o in zip(chunk, outs)])
            append_jsonl(os.path.join(log_dir, "timing.jsonl"), [dict(
                batch_id=batch_id, method=method, n=len(chunk), seconds=round(dt, 3),
                prompt_tokens=sum(o["n_prompt_tokens"] for o in outs),
                output_tokens=sum(o["n_output_tokens"] for o in outs),
                truncated=sum(o["finish_reason"] == "length" for o in outs), t_done=stamp)])
            print(f"[{label}] {method} {i + len(chunk)}/{len(rows)} batch {dt:.1f}s", flush=True)
            batch_id += 1
    return gen_seconds


def pending(req_file, out_path):
    reqs = read_jsonl(req_file)
    done = {r["request_id"] for r in read_jsonl(out_path)}
    return reqs, [r for r in reqs if r["request_id"] not in done], len(done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", required=True, help="key in config.yaml models")
    ap.add_argument("--requests", default=None, help="default: RUN/requests/<model>.jsonl (judge: judge.jsonl)")
    ap.add_argument("--also", action="append", default=[], metavar="REQUESTS:OUTNAME",
                    help="extra request file run with the same loaded model, written to raw/OUTNAME.jsonl")
    ap.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    ap.add_argument("--root", default=None, help="repo root holding data/ (default: this repo)")
    ap.add_argument("--weights-dir", default="/tmp/hf")
    ap.add_argument("--cleanup", action="store_true", help="delete downloaded weights afterwards (also on failure)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    mcfg = cfg["models"][a.model]
    os.environ.update({k: str(v) for k, v in (mcfg.get("env") or {}).items()})  # before anything imports vllm
    seed_everything(cfg["seed"])
    req_file = a.requests or os.path.join(a.run_dir, "requests",
                                          ("judge" if a.model.startswith("judge") else a.model) + ".jsonl")
    jobs = [(req_file, a.model)] + [tuple(s.rsplit(":", 1)) for s in a.also]
    plan = []
    for rf, name in jobs:
        out_path = os.path.join(a.run_dir, "raw", f"{name}.jsonl")
        reqs, todo, n_done = pending(rf, out_path)
        print(f"[{name}] {len(reqs)} requests, {n_done} already done, {len(todo)} to run", flush=True)
        plan.append((rf, name, out_path, reqs, todo))
    log_dir = os.path.join(a.run_dir, "logs", a.model)
    os.makedirs(log_dir, exist_ok=True)
    image_root = repo_path(cfg["data"]["image_root"], a.root)

    mon = GpuMonitor(os.path.join(log_dir, "vram_trace.csv"))
    mon.start()
    ram = RamMonitor(os.path.join(log_dir, "ram_trace.csv"))
    ram.start()
    mon.ram = ram
    t_start = time.time()
    env = dict(model_key=a.model, model_cfg=mcfg, backend=a.backend, seed=cfg["seed"], decoding=cfg["decoding"],
               batch_size=cfg["batch_size"],
               jobs=[dict(requests_file=os.path.relpath(rf, a.run_dir), out=name, n_requests=len(reqs),
                          n_todo=len(todo)) for rf, name, _, reqs, todo in plan],
               started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), env=environment())
    write_json(os.path.join(log_dir, "env.json"), env)
    weights = os.path.join(a.weights_dir, a.model)
    try:
        if not any(todo for *_, todo in plan):
            return
        mon.tag = ram.tag = "load"
        be = MockBackend() if a.backend == "mock" else VllmBackend(mcfg, weights, cfg["seed"])
        env.update(download_seconds=be.download_seconds, load_seconds=be.load_seconds, llm_kwargs=be.llm_kwargs)
        write_json(os.path.join(log_dir, "env.json"), env)
        print(f"[{a.model}] download {be.download_seconds:.0f}s, load {be.load_seconds:.0f}s", flush=True)
        gen = {}
        for rf, name, out_path, reqs, todo in plan:
            gen[name] = round(run_requests(be, todo, out_path, log_dir, cfg, image_root, mon, name), 2)
        env.update(generate_seconds=gen, total_seconds=round(time.time() - t_start, 2),
                   finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        write_json(os.path.join(log_dir, "env.json"), env)
        print(f"[{a.model}] done: generate {gen}", flush=True)
    finally:
        mon.stop()
        ram.stop()
        if a.cleanup and a.backend == "vllm":
            shutil.rmtree(weights, ignore_errors=True)


if __name__ == "__main__":
    main()
