"""Run the whole inference part of the PoC: build requests, then each model in its own process,
then the judge over all QA answers.

  python run_all.py --run-dir RUN [--models qwen,internvl,kimi,judge] [--n-items 2] [--backend mock]

A model that crashes is recorded in run_status.json and the next model still runs.
"""
import argparse
import os
import subprocess
import sys
import time

import pandas as pd

from build_requests import build, build_judge_requests, load_questions, select_items
from common import (HERE, git_commit, load_config, load_prompt, prompt_hashes, read_jsonl, sha256_file,
                    write_json, write_jsonl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--models", default="qwen,internvl,kimi,judge")
    ap.add_argument("--n-items", type=int, default=None)
    ap.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    ap.add_argument("--root", default=None)
    ap.add_argument("--weights-dir", default="/tmp/hf")
    ap.add_argument("--config", default=None)
    ap.add_argument("--judge-check", action="store_true",
                    help="also run every judge model on judge_check.csv (hand-labelled grading cases)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    run = a.run_dir
    os.makedirs(run, exist_ok=True)
    df, csv_path = load_questions(cfg, a.root)
    df = select_items(df, a.n_items, cfg["seed"])
    reqs = build(df, cfg)
    for m, rows in reqs.items():
        write_jsonl(os.path.join(run, "requests", f"{m}.jsonl"), rows)

    manifest = dict(
        run_id=os.path.basename(os.path.abspath(run)), backend=a.backend, models=a.models.split(","),
        git_commit=git_commit(), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seed=cfg["seed"],
        qa_csv=cfg["data"]["qa_csv"], qa_csv_sha256=sha256_file(csv_path), n_items=int(df.sample_id.nunique()),
        n_questions=len(df), items=sorted(df.sample_id.unique()), prompt_sha256=prompt_hashes(),
        config_sha256=sha256_file(a.config or os.path.join(HERE, "config.yaml")), config=cfg,
        calls={m: len(r) for m, r in reqs.items()})
    write_json(os.path.join(run, "manifest.json"), manifest)

    status = {}
    for model in a.models.split(","):
        if model.startswith("judge"):
            qa = [o for m in ("qwen", "internvl", "kimi")
                  for o in read_jsonl(os.path.join(run, "raw", f"{m}.jsonl")) if o["method"] == "qa"]
            jr = build_judge_requests(qa)
            write_jsonl(os.path.join(run, "requests", "judge.jsonl"), jr)
            manifest["calls"][model] = len(jr)
        extra = []
        if model.startswith("judge") and a.judge_check:
            chk = pd.read_csv(os.path.join(HERE, "judge_check.csv"), dtype=str, keep_default_na=False)
            tpl = load_prompt("judge")
            path = os.path.join(run, "requests", "judge_check.jsonl")
            write_jsonl(path, [dict(
                request_id=f"check|{i}", model=model, method="judge", expected=r.expected, image=None,
                sample_id=f"check{i}", label="", prompt=tpl.format(question=r.question, gold=r.gold, answer=r.answer))
                for i, r in chk.iterrows()])
            extra = ["--also", f"{path}:{model}_check"]
            manifest["calls"][f"{model}_check"] = len(chk)
        _run(a, run, model, extra, status, manifest["calls"])
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_json(os.path.join(run, "manifest.json"), manifest)
    print(status)


def _run(a, run, model, extra, status, calls):
    cmd = [sys.executable, os.path.join(HERE, "infer.py"), "--run-dir", run, "--model", model,
           "--backend", a.backend, "--weights-dir", a.weights_dir, "--cleanup"] + extra
    if a.root:
        cmd += ["--root", a.root]
    if a.config:
        cmd += ["--config", a.config]
    log = os.path.join(run, "logs", model, "stdout.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    t0 = time.time()
    print(f"=== {model}: {' '.join(cmd)}", flush=True)
    with open(log, "a") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=HERE)
        for line in p.stdout:
            f.write(line)
            f.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = p.wait()
    names = [model] + [e.rsplit(":", 1)[1] for e in extra[1::2]]
    for name in names:
        n_done = len(read_jsonl(os.path.join(run, "raw", f"{name}.jsonl")))
        n_exp = calls.get(name, 0)
        status[name] = dict(returncode=rc, seconds=round(time.time() - t0, 1), expected=n_exp, done=n_done,
                            complete=rc == 0 and n_done >= n_exp)
        print(f"=== {name}: rc={rc} {n_done}/{n_exp} in {time.time() - t0:.0f}s", flush=True)
    write_json(os.path.join(run, "run_status.json"), status)


if __name__ == "__main__":
    main()
