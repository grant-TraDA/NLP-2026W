"""Run the Phase 2 extra jobs from prebuilt request files (see build_extra.py), one process per model.

  python phase2_extra/run_extra.py --run-dir RUN --requests-from ../../results/phase2_extra/run/requests \
      [--models qwen,internvl,kimi] [--backend vllm|mock] [--root R] [--weights-dir /tmp/hf]

Each model loads once and runs all of its requests (Qwen: Job A + its committee repeat; InternVL, Kimi: Job B).
Outputs: RUN/raw/<model>.jsonl, RUN/logs/<model>/{timing.jsonl,vram_trace.csv,ram_trace.csv,env.json},
RUN/manifest.json, RUN/run_status.json. A crashed model is recorded and the next model still runs.
"""
import argparse
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import HERE as PIPE, git_commit, load_config, prompt_hashes, read_jsonl, sha256_file, write_json  # noqa
from run_all import _run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--requests-from", required=True, help="directory with <model>.jsonl from build_extra.py")
    ap.add_argument("--models", default="qwen,internvl,kimi")
    ap.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    ap.add_argument("--root", default=None)
    ap.add_argument("--weights-dir", default="/tmp/hf")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    run = a.run_dir
    os.makedirs(os.path.join(run, "requests"), exist_ok=True)
    calls = {}
    for fn in sorted(os.listdir(a.requests_from)):
        shutil.copy(os.path.join(a.requests_from, fn), os.path.join(run, "requests", fn))
        if fn.endswith(".jsonl"):
            calls[fn[:-6]] = len(read_jsonl(os.path.join(run, "requests", fn)))
    manifest = dict(run_id=os.path.basename(os.path.abspath(run)), kind="phase2_extra", backend=a.backend,
                    models=a.models.split(","), git_commit=git_commit(), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    seed=cfg["seed"], prompt_sha256=prompt_hashes(),
                    config_sha256=sha256_file(a.config or os.path.join(PIPE, "config.yaml")), config=cfg,
                    requests_sha256={fn: sha256_file(os.path.join(run, "requests", fn))
                                     for fn in sorted(os.listdir(os.path.join(run, "requests")))},
                    calls=calls)
    write_json(os.path.join(run, "manifest.json"), manifest)
    status = {}
    for model in a.models.split(","):
        _run(a, run, model, [], status, calls)
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_json(os.path.join(run, "manifest.json"), manifest)
    print(status)


if __name__ == "__main__":
    main()
