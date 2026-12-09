"""
ST2 (multi-label classification) -- XLM-R fine-tuning V2.

Compared with run_classification.py (V1), everything changes except the loss function (plain BCE by default):
  * epoch selected by macro-AP on valid (instead of F1 at a fixed threshold of 0.3), early stopping,
  * per-label thresholds tuned on valid at the best epoch,
  * separate head LR (1e-3), weight decay without biases/LayerNorm, gradient clipping 1.0, max. 15 epochs,
  * masking of labels that are not annotated in AR / EN,
  * Joint models select the epoch and thresholds on valid BG/PL/RU,
  * training history, thresholds and probabilities are saved (probs.npz).

Usage (from scripts/, PYTHONPATH=..):
  python3 run_class_v2.py                                   # BCE, seed 42
  python3 run_class_v2.py --pos_weight sqrt                 # weighted BCE (extra ablation)
  python3 run_class_v2.py --seeds 42 43 44                  # several seeds
ASL variant: run_class_ASL.py (same settings, different loss function).
"""
import argparse
import json
from pathlib import Path

from baseline_v2 import run_classification_evaluation

LANGS = ["AR", "BG", "EN", "PL", "RU"]
TASK_LANGS = ["BG", "PL", "RU"]
JOINT_CONFIGS = [
    ["BG", "PL", "RU"],
    ["BG", "EN", "PL", "RU"],
    ["AR", "BG", "PL", "RU"],
    ["AR", "BG", "EN", "PL", "RU"],
]


def build_parser(default_loss="bce", default_output_dir="../results/classification_xlm_finetune_v2_bce"):
    p = argparse.ArgumentParser(description="ST2: XLM-R fine-tuning V2")
    p.add_argument("--output_dir", default=default_output_dir)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--model_name", default="xlm-roberta-base")
    # loss function
    p.add_argument("--loss", choices=["bce", "asl"], default=default_loss)
    p.add_argument("--pos_weight", choices=["none", "sqrt"], default="none", help="BCE only")
    p.add_argument("--pos_weight_max", type=float, default=10.0)
    p.add_argument("--asl_gamma_pos", type=float, default=0.0)
    p.add_argument("--asl_gamma_neg", type=float, default=4.0)
    p.add_argument("--asl_clip", type=float, default=0.05)
    # optimisation
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--max_length", type=int, default=160)
    # selection and thresholds
    p.add_argument("--selection_metric", choices=["macro_ap", "macro_f1_tuned"], default="macro_ap")
    p.add_argument("--min_positives_threshold", type=int, default=5)
    # data
    p.add_argument("--languages", nargs="+", default=LANGS)
    p.add_argument("--no_mask", action="store_true", help="disable masking of labels not annotated in AR/EN")
    p.add_argument("--select_on_all_valid", action="store_true",
                   help="Joint: select epoch/thresholds on valid of all languages in the config (as in V1)")
    p.add_argument("--no_save_models", action="store_true")
    return p


def main(argv=None, default_loss="bce", default_output_dir="../results/classification_xlm_finetune_v2_bce"):
    args = build_parser(default_loss, default_output_dir).parse_args(argv)

    model_kwargs = dict(
        model_name=args.model_name,
        loss=args.loss,
        pos_weight=None if args.pos_weight == "none" else args.pos_weight,
        pos_weight_max=args.pos_weight_max,
        asl_gamma_pos=args.asl_gamma_pos,
        asl_gamma_neg=args.asl_gamma_neg,
        asl_clip=args.asl_clip,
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
        min_positives_threshold=args.min_positives_threshold,
    )
    if args.loss == "asl" and model_kwargs["pos_weight"] is not None:
        raise SystemExit("ASL cannot be combined with pos_weight -- use --pos_weight none")

    languages = args.languages
    task_langs = [l for l in TASK_LANGS if l in languages]
    joint_configs = [c for c in JOINT_CONFIGS if all(l in languages for l in c)]
    mask_langs = [] if args.no_mask else [l for l in ["AR", "EN"] if l in languages]

    for seed in args.seeds:
        out_dir = Path(args.output_dir) / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "model_kwargs": model_kwargs, "languages": languages,
                       "task_languages": task_langs, "joint_configs": joint_configs,
                       "mask_unannotated_languages": mask_langs,
                       "select_on_task_valid": not args.select_on_all_valid}, f, indent=2)
        print(f"\n=================== SEED {seed} -> {out_dir} ===================", flush=True)

        run_classification_evaluation(
            languages=languages,
            task_languages=task_langs,
            joint_configs=joint_configs,
            feature_type="xlm_finetune_v2",
            output_dir=str(out_dir),
            save_models=not args.no_save_models,
            seed=seed,
            model_kwargs=model_kwargs,
            mask_unannotated_languages=mask_langs,
            select_on_task_valid=not args.select_on_all_valid,
            save_probs=True,
        )


if __name__ == "__main__":
    main()
