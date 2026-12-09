"""
Logistic-regression baselines (TF-IDF and frozen XLM-R features) for ST1 and ST2, several seeds in one run.

Same code path and settings as the original results (baseline.py: char TF-IDF 2-5 / XLM-R mean embeddings +
OneVsRest LogisticRegression, class_weight="balanced"). Output layout matches the V2 runs:

  ../results/detection_tfidf/seed_<S>/            ../results/classification_tfidf/seed_<S>/
  ../results/detection_xlm_features/seed_<S>/     ../results/classification_xlm_features/seed_<S>/

Each seed folder: evaluations.csv (ST1 incl. Positive-F1), runtime_metrics.csv, hardware_info.json, run_config.json.

Default: seed 42 only. Both pipelines are deterministic (lbfgs ignores random_state, the encoder is frozen and in
eval mode), so other seeds give identical models and numbers -- checked for TF-IDF on BG (seeds 42/43/44: identical
coefficients, Test Macro-F1 0.7383 = the stored result). Pass --seeds 42 43 44 to run them anyway.

Usage (from scripts/, PYTHONPATH=..):
  python3 run_lr_baselines.py                                           # both features, both tasks, seed 42
  python3 run_lr_baselines.py --features tfidf --tasks detection --seeds 42
"""
import argparse
import json
from pathlib import Path

from baseline import run_classification_evaluation, run_detection_evaluation

LANGS = ["AR", "BG", "EN", "PL", "RU"]
TASK_LANGS = ["BG", "PL", "RU"]
JOINT_CONFIGS = [
    ["BG", "PL", "RU"],
    ["BG", "EN", "PL", "RU"],
    ["AR", "BG", "PL", "RU"],
    ["AR", "BG", "EN", "PL", "RU"],
]
OUT_NAMES = {"detection": "detection_{ft}", "classification": "classification_{ft}"}


def main(argv=None):
    p = argparse.ArgumentParser(description="TF-IDF / XLM-R features + LogReg baselines, ST1 and ST2, per seed")
    p.add_argument("--features", nargs="+", choices=["tfidf", "xlm_features"], default=["tfidf", "xlm_features"])
    p.add_argument("--tasks", nargs="+", choices=["detection", "classification"],
                   default=["detection", "classification"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--results_dir", default="../results")
    p.add_argument("--data_dir", default="../data")
    p.add_argument("--save_models", action="store_true",
                   help="also save the fitted pipelines (xlm_features pickles the encoder: ~1 GB per model)")
    args = p.parse_args(argv)

    for ft in args.features:
        for task in args.tasks:
            for seed in args.seeds:
                out_dir = Path(args.results_dir) / OUT_NAMES[task].format(ft=ft) / f"seed_{seed}"
                out_dir.mkdir(parents=True, exist_ok=True)
                with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
                    json.dump({"seed": seed, "task": task, "feature_type": ft, "languages": LANGS,
                               "task_languages": TASK_LANGS, "joint_configs": JOINT_CONFIGS}, f, indent=2)
                print(f"\n=================== {task} | {ft} | SEED {seed} -> {out_dir} ===================",
                      flush=True)
                run = run_detection_evaluation if task == "detection" else run_classification_evaluation
                run(languages=LANGS, task_languages=TASK_LANGS, joint_configs=JOINT_CONFIGS, feature_type=ft,
                    data_dir_prefix=args.data_dir, output_dir=str(out_dir), save_models=args.save_models, seed=seed)


if __name__ == "__main__":
    main()
