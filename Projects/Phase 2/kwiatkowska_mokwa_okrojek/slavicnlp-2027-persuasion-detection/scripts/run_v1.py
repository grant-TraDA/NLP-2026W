"""
XLM-R fine-tuning V1 (the original "before" models), several seeds in one run.

Same code as the original V1 results (baseline.py + XLMFineTunedClassifier: 10 epochs, fixed threshold 0.3,
ST1 epoch selected by positive-class F1 at 0.3, ST2 by Macro-F1 at 0.3). Only the seed and the output folder change:

  --task detection       -> ../results/detection_xlm_finetune/seed_<S>/
  --task classification  -> ../results/classification_xlm_finetune/seed_<S>/
                            + adjusted_th.py on the saved models (per-label thresholds tuned on valid):
                              evaluation_adjusted_th.csv, learned_thresholds.csv (needed by run_st1_v1.sh)

Models are saved (models/), because the V1 ST1 rules (run_st1_v1.sh) and the adjusted thresholds load them.

Usage (from scripts/, PYTHONPATH=..):
  python3 run_v1.py --task detection --seeds 42 43 44
  python3 run_v1.py --task classification --seeds 42 43 44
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


def main(argv=None):
    p = argparse.ArgumentParser(description="XLM-R fine-tuning V1, per seed")
    p.add_argument("--task", choices=["detection", "classification"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--output_dir", default=None,
                   help="default: ../results/detection_xlm_finetune or ../results/classification_xlm_finetune")
    p.add_argument("--data_dir", default="../data")
    p.add_argument("--skip_adjusted_th", action="store_true", help="classification: do not run adjusted_th.py")
    args = p.parse_args(argv)

    root = Path(args.output_dir or f"../results/{args.task}_xlm_finetune")
    for seed in args.seeds:
        out_dir = root / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "task": args.task, "feature_type": "xlm_finetune", "languages": LANGS,
                       "task_languages": TASK_LANGS, "joint_configs": JOINT_CONFIGS}, f, indent=2)
        print(f"\n=================== V1 {args.task} | SEED {seed} -> {out_dir} ===================", flush=True)

        run = run_detection_evaluation if args.task == "detection" else run_classification_evaluation
        run(languages=LANGS, task_languages=TASK_LANGS, joint_configs=JOINT_CONFIGS, feature_type="xlm_finetune",
            data_dir_prefix=args.data_dir, output_dir=str(out_dir), save_models=True, seed=seed)

        if args.task == "classification" and not args.skip_adjusted_th:
            from adjusted_th import run_threshold_adjustment  # same settings as the original V1 "tuned th"
            print(f"\n--- adjusted thresholds | SEED {seed} ---", flush=True)
            run_threshold_adjustment(results_dir=out_dir, data_dir=Path(args.data_dir), languages=LANGS,
                                     task_languages=TASK_LANGS, joint_configs=JOINT_CONFIGS, min_positives=5,
                                     fallback_threshold=0.3, tune_global_fallback=False, seed=seed)


if __name__ == "__main__":
    main()
