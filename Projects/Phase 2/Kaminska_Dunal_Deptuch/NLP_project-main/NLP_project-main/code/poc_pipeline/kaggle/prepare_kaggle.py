"""Build the private Kaggle dataset (bundle.tar.gz) and a kernel folder for one run.

  python kaggle/prepare_kaggle.py --run-id smoke --n-items 2 --models qwen,internvl,kimi,judge --judge-check
then (see run_poc.sh):
  kaggle datasets create -p build/dataset   (first time)  |  kaggle datasets version -p build/dataset -m "..."
  kaggle kernels push -p build/kernel_<run-id>
"""
import argparse
import io
import json
import os
import sys
import tarfile
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import REPO, git_commit, load_config  # noqa: E402

def _kaggle_user():
    """Kaggle username: $KAGGLE_USER, else ~/.kaggle/kaggle.json, else the account the PoC was run on."""
    if os.environ.get("KAGGLE_USER"):
        return os.environ["KAGGLE_USER"]
    cred = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(cred):
        with open(cred) as f:
            return json.load(f).get("username") or "deptuchmateusz"
    return "deptuchmateusz"


USER = _kaggle_user()
DATASET = "attackviz-poc-bundle"
EXTRA_REQUESTS = "results/phase2_extra/run/requests"
PIP = ["vllm==0.34.0", "pyyaml", "pandas"]


def add(tar, path, arc):
    tar.add(path, arcname=arc, recursive=False)


def build_dataset(out):
    cfg = load_config()
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(os.path.join(REPO, cfg["data"]["qa_csv"]), encoding="utf-8-sig", dtype=str)
    imgs = sorted(set(df.clean_image) | set(df.misleading_image))
    files = []
    for d in ["code/poc_pipeline", "code/poc_pipeline/prompts", "code/poc_pipeline/kaggle",
              "code/poc_pipeline/phase2_extra"]:
        for fn in sorted(os.listdir(os.path.join(REPO, d))):
            p = os.path.join(REPO, d, fn)
            if os.path.isfile(p) and fn.endswith((".py", ".txt", ".yaml", ".csv")) and fn != "launcher.py":
                files.append(f"{d}/{fn}")
    files += ["code/attackviz_hf/annot_common.py", "code/attackviz_hf/load_attackviz.py", cfg["data"]["qa_csv"]]
    extra_req = os.path.join(REPO, EXTRA_REQUESTS)          # prebuilt Phase 2 extra requests (build_extra.py)
    if os.path.isdir(extra_req):
        files += [f"{EXTRA_REQUESTS}/{fn}" for fn in sorted(os.listdir(extra_req))]
    files += [f"{cfg['data']['image_root']}/{p}" for p in imgs]
    with tarfile.open(os.path.join(out, "bundle.tar.gz"), "w:gz") as tar:
        for f in files:
            tar.add(os.path.join(REPO, f), arcname=f, recursive=False)
        info = json.dumps(dict(git_commit=git_commit(), built=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                               files=len(files))).encode()
        ti = tarfile.TarInfo("BUNDLE_INFO.json")
        ti.size = len(info)
        tar.addfile(ti, io.BytesIO(info))
    json.dump({"title": "AttackViz PoC bundle", "id": f"{USER}/{DATASET}", "licenses": [{"name": "other"}],
               "isPrivate": True}, open(os.path.join(out, "dataset-metadata.json"), "w"), indent=2)
    print(f"dataset: {len(files)} files ({len(imgs)} images) -> {out}/bundle.tar.gz")


def build_kernel(out, run_id, models, n_items, judge_check, entry="run_all"):
    os.makedirs(out, exist_ok=True)
    src = open(os.path.join(HERE, "launcher.py")).read()
    src = (src.replace('"__RUN_ID__"', json.dumps(run_id)).replace('"__MODELS__"', json.dumps(models))
           .replace("__N_ITEMS__", str(n_items or 0)).replace("__JUDGE_CHECK__", str(bool(judge_check)))
           .replace("__PIP__", json.dumps(PIP)).replace('"__ENTRY__"', json.dumps(entry))
           .replace('"__EXTRA_REQUESTS__"', json.dumps(EXTRA_REQUESTS)))
    slug = f"attackviz-poc-{run_id}"
    open(os.path.join(out, "run.py"), "w").write(src)
    json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
               "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": [f"{USER}/{DATASET}"], "kernel_sources": [], "competition_sources": [],
               "model_sources": []}, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
    print(f"kernel: {USER}/{slug} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--models", default="qwen,internvl,kimi,judge")
    ap.add_argument("--n-items", type=int, default=0)
    ap.add_argument("--judge-check", action="store_true")
    ap.add_argument("--entry", choices=["run_all", "run_extra"], default="run_all",
                    help="run_extra = Phase 2 extra jobs from the prebuilt requests")
    ap.add_argument("--build-dir", default=os.path.join(HERE, "build"))
    a = ap.parse_args()
    build_dataset(os.path.join(a.build_dir, "dataset"))
    build_kernel(os.path.join(a.build_dir, f"kernel_{a.run_id}"), a.run_id, a.models, a.n_items, a.judge_check,
                 a.entry)


if __name__ == "__main__":
    main()
