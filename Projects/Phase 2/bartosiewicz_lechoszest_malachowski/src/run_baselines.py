"""Run Phase 2 baselines across classical and fine-tuned multilingual encoder classes."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import sklearn
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.run_eda import normalise_text, normalise_url
from src.run_poc import LABEL_TO_INT, PeakRssMonitor, PocConfig, build_pipeline


SEEDS = (42, 7, 123)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_probabilities(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
    return {
        "rows": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
        "decision_threshold": threshold,
        "positive_f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "positive_precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
        "positive_recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5,
        "confusion_matrix": cm,
    }


def aggregate_seed_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = [
        "positive_f1",
        "macro_f1",
        "weighted_f1",
        "positive_precision",
        "positive_recall",
        "accuracy",
        "roc_auc",
    ]
    agg: dict[str, Any] = {"n_seeds": len(runs)}
    for k in metric_keys:
        vals = [r[k] for r in runs]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return agg


def paired_bootstrap_ci(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for F1(preds_b) - F1(preds_a)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        f1_a = f1_score(yt, preds_a[idx], pos_label=1, zero_division=0)
        f1_b = f1_score(yt, preds_b[idx], pos_label=1, zero_division=0)
        deltas[b] = f1_b - f1_a
    obs = float(
        f1_score(y_true, preds_b, pos_label=1, zero_division=0)
        - f1_score(y_true, preds_a, pos_label=1, zero_division=0)
    )
    return {
        "observed_delta_pos_f1": obs,
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
    }


class HeadTailTokenizedDataset(Dataset):
    """Tokenize long articles keeping head_len + tail_len tokens within 512 max length."""

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray,
        tokenizer: Any,
        max_length: int = 512,
        head_tokens: int = 382,
        tail_tokens: int = 128,
    ) -> None:
        self.labels = labels.astype(np.int64)
        self.input_ids: list[torch.Tensor] = []
        self.attention_mask: list[torch.Tensor] = []
        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id
        pad_id = tokenizer.pad_token_id
        inner_max = max_length - 2

        for txt in texts:
            ids = tokenizer.encode(txt, add_special_tokens=False, truncation=False)
            if len(ids) > inner_max:
                ids = ids[:head_tokens] + ids[-tail_tokens:]
                ids = ids[:inner_max]
            seq = [cls_id] + ids + [sep_id]
            mask = [1] * len(seq)
            pad_len = max_length - len(seq)
            if pad_len > 0:
                seq = seq + [pad_id] * pad_len
                mask = mask + [0] * pad_len
            self.input_ids.append(torch.tensor(seq, dtype=torch.long))
            self.attention_mask.append(torch.tensor(mask, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def load_optional_targets(
    malint_all_df: pd.DataFrame,
    multidis_dir: Path,
    mipd_dir: Path,
) -> dict[str, tuple[list[str], np.ndarray, list[str]]]:
    targets: dict[str, tuple[list[str], np.ndarray, list[str]]] = {}
    md_test = multidis_dir / "test.csv"
    md_full = multidis_dir / "full_dataset.csv"
    if md_test.is_file():
        df = pd.read_csv(md_test)
        texts = df["content"].fillna("").astype(str).tolist()
        y = (df["label"].astype(str).str.lower() == "fake").astype(int).to_numpy()
        ids = df["Article_ID"].astype(str).tolist()
        targets["multidis_test_raw499"] = (texts, y, ids)

        if md_full.is_file():
            full_df = pd.read_csv(md_full)
            app3 = full_df[full_df["Article_Rating_Approach"].astype(str) == "3"]
            id_to_url = dict(zip(app3["Article_ID"].astype(str), app3["Article_URL"].astype(str).map(normalise_url)))
            md_urls = df["Article_ID"].astype(str).map(id_to_url).fillna("")
            md_body = normalise_text(df["content"])

            mal_urls = set(malint_all_df["article_url"].astype(str).map(normalise_url)) - {""}
            mal_bodies = set(normalise_text(malint_all_df["article_body"])) - {""}
            clean_mask = (~md_urls.isin(mal_urls)) & (~md_body.isin(mal_bodies))
            cdf = df.loc[clean_mask].reset_index(drop=True)
            targets["multidis_test_clean214"] = (
                cdf["content"].fillna("").astype(str).tolist(),
                (cdf["label"].astype(str).str.lower() == "fake").astype(int).to_numpy(),
                cdf["Article_ID"].astype(str).tolist(),
            )

    mipd_test = mipd_dir / "disinformation" / "test.csv"
    if mipd_test.is_file():
        tdf = pd.read_csv(mipd_test)
        texts = tdf["article"].fillna("").astype(str).tolist()
        y = tdf["disinformation"].astype(int).to_numpy()
        ids = [f"mipd_test_{i}" for i in range(len(tdf))]
        targets["mipd_test_1521"] = (texts, y, ids)

    return targets


def run_classical_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    extra_targets: dict[str, tuple[list[str], np.ndarray, list[str]]],
    output_dir: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    y_train = train_df["label"].map(LABEL_TO_INT).astype(int).to_numpy()
    y_val = val_df["label"].map(LABEL_TO_INT).astype(int).to_numpy()
    y_test = test_df["label"].map(LABEL_TO_INT).astype(int).to_numpy()
    p_train = float(np.mean(y_train))

    # Trivial baselines across all datasets
    trivial: dict[str, Any] = {}
    all_eval_sets = {
        "malint_test": y_test,
        **{k: v[1] for k, v in extra_targets.items()},
    }
    for split_key, yt in all_eval_sets.items():
        maj_probs = np.zeros_like(yt, dtype=np.float64)
        strat_runs = []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            draws = (rng.random(len(yt)) < p_train).astype(np.float64)
            strat_runs.append(evaluate_probabilities(yt, draws, threshold=0.5))
        trivial[split_key] = {
            "majority_credible": evaluate_probabilities(yt, maj_probs, threshold=0.5),
            "stratified_random_3seed": aggregate_seed_runs(strat_runs),
        }

    # TF-IDF + Logistic Regression across 3 seeds
    per_seed: list[dict[str, Any]] = []
    seed42_test_preds = np.zeros_like(y_test)
    train_times = []
    peak_rss_list = []

    for sd in SEEDS:
        cfg = PocConfig(seed=sd)
        pipe = build_pipeline(cfg)
        with PeakRssMonitor() as mem:
            t0 = time.perf_counter()
            pipe.fit(train_df["content"].astype(str), y_train)
            t_train = time.perf_counter() - t0

            t_v0 = time.perf_counter()
            val_probs = pipe.predict_proba(val_df["content"].astype(str))[:, 1]
            t_val = time.perf_counter() - t_v0

            t_te0 = time.perf_counter()
            test_probs = pipe.predict_proba(test_df["content"].astype(str))[:, 1]
            t_test = time.perf_counter() - t_te0

            val_eval = evaluate_probabilities(y_val, val_probs, threshold=0.5)
            val_eval["inference_seconds"] = t_val
            test_eval = evaluate_probabilities(y_test, test_probs, threshold=0.5)
            test_eval["inference_seconds"] = t_test
            test_eval["inference_ms_per_item"] = t_test * 1000.0 / len(y_test)

            ext_evals: dict[str, Any] = {}
            for k, (texts, yt, ids) in extra_targets.items():
                t_e0 = time.perf_counter()
                ep = pipe.predict_proba(texts)[:, 1]
                t_e = time.perf_counter() - t_e0
                ev = evaluate_probabilities(yt, ep, threshold=0.5)
                ev["inference_seconds"] = t_e
                ev["inference_ms_per_item"] = t_e * 1000.0 / len(yt)
                ext_evals[k] = ev
                if sd == 42:
                    pd.DataFrame({
                        "article_id": ids,
                        "gold_label": yt,
                        "predicted_label": (ep >= 0.5).astype(int),
                        "disinformation_probability": ep,
                    }).to_csv(output_dir / f"predictions_tfidf_lr_{k}_seed42.csv", index=False)

        if sd == 42:
            seed42_test_preds = (test_probs >= 0.5).astype(int)
        train_times.append(t_train)
        peak_rss_list.append(mem.peak_megabytes)
        per_seed.append({
            "seed": sd,
            "training_seconds": t_train,
            "peak_rss_mb": mem.peak_megabytes,
            "malint_validation": val_eval,
            "malint_test": test_eval,
            **ext_evals,
        })

    summary = {
        "trivial_baselines": trivial,
        "tfidf_lr": {
            "seeds": list(SEEDS),
            "training_seconds_mean": float(np.mean(train_times)),
            "peak_rss_mb_max": float(np.max(peak_rss_list)),
            "malint_validation_agg": aggregate_seed_runs([r["malint_validation"] for r in per_seed]),
            "malint_test_agg": aggregate_seed_runs([r["malint_test"] for r in per_seed]),
            **{
                f"{k}_agg": aggregate_seed_runs([r[k] for r in per_seed])
                for k in extra_targets
            },
            "per_seed": per_seed,
        },
    }
    return summary, seed42_test_preds


@torch.no_grad()
def predict_encoder(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    probs_all: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    t0 = time.perf_counter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        probs_all.append(probs.cpu().numpy())
    elapsed = time.perf_counter() - t0
    return np.concatenate(probs_all, axis=0), elapsed


def run_xlmr_suite(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    extra_targets: dict[str, tuple[list[str], np.ndarray, list[str]]],
    output_dir: Path,
    epochs: int = 4,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 2e-5,
) -> tuple[dict[str, Any], np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    y_train = train_df["label"].map(LABEL_TO_INT).astype(int).to_numpy()
    y_val = val_df["label"].map(LABEL_TO_INT).astype(int).to_numpy()
    y_test = test_df["label"].map(LABEL_TO_INT).astype(int).to_numpy()

    t_tok0 = time.perf_counter()
    ds_train = HeadTailTokenizedDataset(train_df["content"].astype(str).tolist(), y_train, tokenizer)
    ds_val = HeadTailTokenizedDataset(val_df["content"].astype(str).tolist(), y_val, tokenizer)
    ds_test = HeadTailTokenizedDataset(test_df["content"].astype(str).tolist(), y_test, tokenizer)
    ds_extra = {
        k: (HeadTailTokenizedDataset(texts, yt, tokenizer), yt, ids)
        for k, (texts, yt, ids) in extra_targets.items()
    }
    tokenization_seconds = time.perf_counter() - t_tok0

    # Balanced class weights matching LogisticRegression('balanced')
    n_samples = len(y_train)
    w0 = n_samples / (2.0 * np.sum(y_train == 0))
    w1 = n_samples / (2.0 * np.sum(y_train == 1))
    class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)

    per_seed: list[dict[str, Any]] = []
    seed42_test_preds = np.zeros_like(y_test)
    use_amp = device.type == "cuda"

    for sd in SEEDS:
        set_all_seeds(sd)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        with PeakRssMonitor() as mem:
            model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
            gen = torch.Generator()
            gen.manual_seed(sd)
            train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True, generator=gen)
            total_steps = max(1, (len(train_loader) * epochs) // grad_accum)
            scheduler = get_linear_schedule_with_warmup(
                optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
            )
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

            best_val_f1 = -1.0
            best_epoch = 1
            best_state: dict[str, torch.Tensor] | None = None

            t_train0 = time.perf_counter()
            for ep in range(1, epochs + 1):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                for step_idx, batch in enumerate(train_loader, start=1):
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                        loss = loss_fn(logits, labels) / grad_accum
                    scaler.scale(loss).backward()
                    if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()

                val_probs_ep, _ = predict_encoder(model, ds_val, device)
                val_f1_ep = float(f1_score(y_val, (val_probs_ep >= 0.5).astype(int), pos_label=1, zero_division=0))
                if val_f1_ep > best_val_f1:
                    best_val_f1 = val_f1_ep
                    best_epoch = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            training_seconds = time.perf_counter() - t_train0
            if best_state is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

            val_probs, val_sec = predict_encoder(model, ds_val, device)
            test_probs, test_sec = predict_encoder(model, ds_test, device)
            val_eval = evaluate_probabilities(y_val, val_probs, threshold=0.5)
            val_eval["inference_seconds"] = val_sec
            val_eval["inference_ms_per_item"] = val_sec * 1000.0 / len(y_val)

            test_eval = evaluate_probabilities(y_test, test_probs, threshold=0.5)
            test_eval["inference_seconds"] = test_sec
            test_eval["inference_ms_per_item"] = test_sec * 1000.0 / len(y_test)

            pd.DataFrame({
                "article_id": test_df["article_id"],
                "gold_label": y_test,
                "predicted_label": (test_probs >= 0.5).astype(int),
                "disinformation_probability": test_probs,
            }).to_csv(output_dir / f"predictions_xlmr_malint_test_seed{sd}.csv", index=False)

            ext_evals: dict[str, Any] = {}
            for k, (dset, yt, ids) in ds_extra.items():
                ep_probs, ep_sec = predict_encoder(model, dset, device)
                ev = evaluate_probabilities(yt, ep_probs, threshold=0.5)
                ev["inference_seconds"] = ep_sec
                ev["inference_ms_per_item"] = ep_sec * 1000.0 / len(yt)
                ext_evals[k] = ev
                if sd == 42:
                    pd.DataFrame({
                        "article_id": ids,
                        "gold_label": yt,
                        "predicted_label": (ep_probs >= 0.5).astype(int),
                        "disinformation_probability": ep_probs,
                    }).to_csv(output_dir / f"predictions_xlmr_{k}_seed42.csv", index=False)

            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                if device.type == "cuda"
                else 0.0
            )

        if sd == 42:
            seed42_test_preds = (test_probs >= 0.5).astype(int)

        per_seed.append({
            "seed": sd,
            "best_epoch": best_epoch,
            "training_seconds": training_seconds,
            "peak_rss_mb": mem.peak_megabytes,
            "peak_gpu_vram_mb": peak_vram_mb,
            "malint_validation": val_eval,
            "malint_test": test_eval,
            **ext_evals,
        })
        print(
            f"[XLM-R seed={sd}] best_ep={best_epoch} train={training_seconds:.1f}s "
            f"MALINT test pos_F1={test_eval['positive_f1']:.4f} "
            + " ".join(f"{k}_pos_F1={ext_evals[k]['positive_f1']:.4f}" for k in ext_evals),
            flush=True,
        )

        del model, optimizer, scheduler, best_state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "checkpoint": model_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "hyperparameters": {
            "max_length": 512,
            "windowing": "head_382_plus_tail_128",
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "learning_rate": lr,
            "weight_decay": 0.01,
            "warmup_ratio": 0.10,
            "fp16": use_amp,
            "class_weights": "balanced",
            "decision_threshold": 0.5,
            "seeds": list(SEEDS),
        },
        "tokenization_seconds": tokenization_seconds,
        "training_seconds_mean": float(np.mean([r["training_seconds"] for r in per_seed])),
        "training_seconds_std": float(np.std([r["training_seconds"] for r in per_seed], ddof=1)),
        "peak_rss_mb_max": float(np.max([r["peak_rss_mb"] for r in per_seed])),
        "peak_gpu_vram_mb_max": float(np.max([r["peak_gpu_vram_mb"] for r in per_seed])),
        "malint_validation_agg": aggregate_seed_runs([r["malint_validation"] for r in per_seed]),
        "malint_test_agg": aggregate_seed_runs([r["malint_test"] for r in per_seed]),
        **{
            f"{k}_agg": aggregate_seed_runs([r[k] for r in per_seed])
            for k in ds_extra
        },
        "per_seed": per_seed,
    }
    return summary, seed42_test_preds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--malint-dir", type=Path, default=Path("data/MALINT/MALINT"))
    p.add_argument("--multidis-dir", type=Path, default=Path("data/MultiDis"))
    p.add_argument("--mipd-dir", type=Path, default=Path("data/MIPD"))
    p.add_argument("--encoder-model", type=str, default="FacebookAI/xlm-roberta-base")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/baselines"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.malint_dir / "train.csv")
    val_df = pd.read_csv(args.malint_dir / "valid.csv")
    test_df = pd.read_csv(args.malint_dir / "test.csv")
    y_test = test_df["label"].map(LABEL_TO_INT).astype(int).to_numpy()

    malint_all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    extra_targets = load_optional_targets(malint_all_df, args.multidis_dir, args.mipd_dir)

    classical_summary, lr_seed42_preds = run_classical_suite(
        train_df, val_df, test_df, extra_targets, args.output_dir
    )
    xlmr_summary, xlmr_seed42_preds = run_xlmr_suite(
        args.encoder_model,
        train_df,
        val_df,
        test_df,
        extra_targets,
        args.output_dir,
        epochs=args.epochs,
    )

    import transformers
    boot_h5 = paired_bootstrap_ci(y_test, lr_seed42_preds, xlmr_seed42_preds)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "classical": classical_summary,
        "xlm_roberta_base": xlmr_summary,
        "paired_bootstrap_malint_test_seed42_xlmr_minus_tfidf": boot_h5,
    }

    out_file = args.output_dir / "metrics_summary.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved multi-class baseline summary -> {out_file}")


if __name__ == "__main__":
    main()
