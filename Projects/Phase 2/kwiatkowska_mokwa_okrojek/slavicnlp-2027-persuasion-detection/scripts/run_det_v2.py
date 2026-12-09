"""
ST1 (binary detection) -- XLM-R fine-tuning V2, plain BCE.

Compared with run_detection.py (V1):
  * epoch selected on valid with the threshold tuned at every epoch -- by positive-class F1 (default,
    = official ST1 metric) or by Macro-F1 (--selection_metric macro_f1_tuned, the first V2 runs);
    V1 used positive-class F1 at a FIXED threshold 0.3.
    Caveat: when positives are the majority (AR/EN valid), positive-class F1 can be maximised by "always 1"
    (threshold at the bottom of the grid). Joint models select on BG/PL/RU (~balanced), so the task rows are
    not affected; check mono_AR / mono_EN thresholds in learned_thresholds.csv.
  * decision threshold tuned on valid at the best epoch (instead of a fixed 0.3),
  * early stopping, max. 15 epochs, separate head LR, gradient clipping,
  * Joint models select the epoch and threshold on valid BG/PL/RU,
  * thresholds, training history and P(y=1|x) are saved (probs.npz).
No class weights and no ASL: BG/PL/RU are ~balanced, and the AR/EN imbalance is handled by the tuned threshold.

Usage (from scripts/, PYTHONPATH=..):
  python3 run_det_v2.py
  python3 run_det_v2.py --seeds 42 43 44                                   # selection by positive-class F1
  python3 run_det_v2.py --seeds 42 43 44 --selection_metric macro_f1_tuned # selection by Macro-F1 (first V2 runs)
"""
import argparse
import json
from pathlib import Path

from baseline_v2 import run_detection_evaluation

LANGS = ["AR", "BG", "EN", "PL", "RU"]
TASK_LANGS = ["BG", "PL", "RU"]
JOINT_CONFIGS = [
    ["BG", "PL", "RU"],
    ["BG", "EN", "PL", "RU"],
    ["AR", "BG", "PL", "RU"],
    ["AR", "BG", "EN", "PL", "RU"],
]


def build_parser():
    p = argparse.ArgumentParser(description="ST1: XLM-R fine-tuning V2 (detection)")
    p.add_argument("--output_dir", default="../results/detection_xlm_finetune_v2")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--model_name", default="xlm-roberta-base")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--max_length", type=int, default=160)
    p.add_argument("--languages", nargs="+", default=LANGS)
    p.add_argument("--select_on_all_valid", action="store_true",
                   help="Joint: select epoch/threshold on valid of all languages in the config (as in V1)")
    p.add_argument("--no_save_models", action="store_true")
    p.add_argument("--selection_metric", choices=["macro_f1_tuned", "pos_f1_tuned"], default="pos_f1_tuned",
                   help="Metric that selects the epoch AND tunes the threshold on valid: pos_f1_tuned = F1 of the "
                        "positive class (official ST1 metric, default); macro_f1_tuned = Macro-F1 over classes 0/1 "
                        "(the first V2 runs)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    model_kwargs = dict(
        model_name=args.model_name,
        loss="bce",
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        grad_clip=args.grad_clip,
        max_length=args.max_length,
        selection_metric=args.selection_metric,
    )

    languages = args.languages
    task_langs = [l for l in TASK_LANGS if l in languages]
    joint_configs = [c for c in JOINT_CONFIGS if all(l in languages for l in c)]

    for seed in args.seeds:
        out_dir = Path(args.output_dir) / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "model_kwargs": model_kwargs, "languages": languages,
                       "task_languages": task_langs, "joint_configs": joint_configs,
                       "select_on_task_valid": not args.select_on_all_valid}, f, indent=2)
        print(f"\n=================== SEED {seed} -> {out_dir} ===================", flush=True)

        run_detection_evaluation(
            languages=languages,
            task_languages=task_langs,
            joint_configs=joint_configs,
            feature_type="xlm_finetune_v2",
            output_dir=str(out_dir),
            save_models=not args.no_save_models,
            seed=seed,
            model_kwargs=model_kwargs,
            select_on_task_valid=not args.select_on_all_valid,
            save_probs=True,
        )


if __name__ == "__main__":
    main()
