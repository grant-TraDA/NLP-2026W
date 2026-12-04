"""Kaggle kernel entry point (GPU T4 x2). Generated settings are at the top; see prepare_kaggle.py.

Finds bundle.tar.gz in the attached private dataset, installs the pinned inference stack,
runs run_all.py and leaves every output in /kaggle/working/<RUN_ID>.
"""
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time

RUN_ID = "__RUN_ID__"
MODELS = "__MODELS__"
N_ITEMS = __N_ITEMS__
JUDGE_CHECK = __JUDGE_CHECK__
PIP = __PIP__
ENTRY = "__ENTRY__"                 # run_all (PoC) or run_extra (Phase 2 extra jobs)
EXTRA_REQUESTS = "__EXTRA_REQUESTS__"

t0 = time.time()
sh = lambda c: subprocess.run(c, shell=True, check=False)  # noqa: E731
sh("nvidia-smi; df -h /tmp /kaggle/working; free -g; python --version")

root = "/tmp/poc"
bundle = (glob.glob("/kaggle/input/**/bundle.tar.gz", recursive=True) or [None])[0]
if bundle:                                    # archive kept as is
    os.makedirs(root, exist_ok=True)
    with tarfile.open(bundle) as t:
        t.extractall(root, filter="data")
else:                                         # Kaggle auto-extracts archives: copy the extracted tree
    info = glob.glob("/kaggle/input/**/BUNDLE_INFO.json", recursive=True)
    assert info, "bundle not found: " + str(glob.glob("/kaggle/input/**", recursive=True)[:20])
    bundle = os.path.dirname(info[0])
    shutil.copytree(bundle, root, dirs_exist_ok=True)
print("bundle:", bundle, "->", root, flush=True)

t_pip = time.time()
rc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP]).returncode
print(f"pip install rc={rc} in {time.time() - t_pip:.0f}s", flush=True)
run_dir = f"/kaggle/working/{RUN_ID}"
os.makedirs(run_dir, exist_ok=True)
sh(f"{sys.executable} -m pip freeze > {run_dir}/pip_freeze.txt")
with open(f"{run_dir}/kernel_timing.txt", "w") as f:
    f.write(f"pip_install_seconds={time.time() - t_pip:.1f}\n")

env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
           VLLM_WORKER_MULTIPROC_METHOD="spawn")
if ENTRY == "run_extra":
    cmd = [sys.executable, f"{root}/code/poc_pipeline/phase2_extra/run_extra.py", "--run-dir", run_dir,
           "--requests-from", f"{root}/{EXTRA_REQUESTS}", "--models", MODELS, "--root", root, "--weights-dir", "/tmp/hf"]
else:
    cmd = [sys.executable, f"{root}/code/poc_pipeline/run_all.py", "--run-dir", run_dir, "--models", MODELS,
           "--root", root, "--weights-dir", "/tmp/hf"]
if N_ITEMS and ENTRY == "run_all":
    cmd += ["--n-items", str(N_ITEMS)]
if JUDGE_CHECK and ENTRY == "run_all":
    cmd.append("--judge-check")
print(" ".join(cmd), flush=True)
rc = subprocess.run(cmd, env=env, cwd=f"{root}/code/poc_pipeline").returncode
with open(f"{run_dir}/kernel_timing.txt", "a") as f:
    f.write(f"run_all_rc={rc}\nkernel_total_seconds={time.time() - t0:.1f}\n")
print(f"run_all rc={rc}; kernel total {time.time() - t0:.0f}s", flush=True)
