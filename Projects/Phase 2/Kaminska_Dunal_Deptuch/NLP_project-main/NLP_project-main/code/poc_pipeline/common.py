"""Shared helpers: paths, config, hashing, jsonl IO."""
import hashlib
import json
import os
import random
import subprocess

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PROMPT_DIR = os.path.join(HERE, "prompts")

VLM_METHODS = ["m0_detect", "m1_plain", "m2_defect_aware", "m3_cot", "qa"]
RELEVANCE_METHODS = ["m0_detect", "m1_plain", "m2_defect_aware", "m3_cot"]


def load_config(path=None):
    with open(path or os.path.join(HERE, "config.yaml")) as f:
        return yaml.safe_load(f)


def repo_path(p, root=None):
    return p if os.path.isabs(p) else os.path.join(root or REPO, p)


def load_prompt(method):
    with open(os.path.join(PROMPT_DIR, f"{method}.txt")) as f:
        return f.read().strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_hashes():
    return {fn: sha256_file(os.path.join(PROMPT_DIR, fn)) for fn in sorted(os.listdir(PROMPT_DIR))}


def git_commit():
    info = os.path.join(REPO, "BUNDLE_INFO.json")      # Kaggle: no .git, the bundle records the commit
    if os.path.exists(info):
        with open(info) as f:
            return json.load(f).get("git_commit")
    try:
        out = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "code/poc_pipeline"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else None
    except Exception:
        return None


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
