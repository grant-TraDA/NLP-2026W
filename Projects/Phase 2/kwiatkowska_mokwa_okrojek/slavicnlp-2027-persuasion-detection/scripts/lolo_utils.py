import gc
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from .xlm_classifier import (
    TextClassificationDataset,
    XLMFineTunedClassifier,
    set_seed,
)


def prepare_lolo_data(experiment, *, datasets, mlb):

    train_languages = experiment["train_languages"]
    test_language = experiment["test_language"]

    assert test_language not in train_languages

    train = pd.concat([
        datasets[lang].query("split == 'train'")
        for lang in train_languages
    ], ignore_index=True)

    valid = pd.concat([
        datasets[lang].query("split == 'valid'")
        for lang in train_languages
    ], ignore_index=True)

    test = datasets[test_language].query(
        "split == 'test'"
    ).reset_index(drop=True)

    return (
        train["content"].tolist(),
        mlb.transform(train["techniques"]),
        valid["content"].tolist(),
        mlb.transform(valid["techniques"]),
        test["content"].tolist(),
        mlb.transform(test["techniques"])
    )


def prepare_extended_lolo_data(experiment, *, datasets, mlb, core_languages, language_masks):

    train_langs = experiment["train_languages"]
    test_lang = experiment["test_language"]

    assert test_lang not in train_langs

    train = pd.concat([
        datasets[lang].query("split == 'train'")
        for lang in train_langs
    ], ignore_index=True)

    valid = pd.concat([
        datasets[lang].query("split == 'valid'")
        for lang in train_langs
        if lang in core_languages
    ], ignore_index=True)

    test = datasets[test_lang].query(
        "split == 'test'"
    ).reset_index(drop=True)

    masks = np.stack([
        language_masks[lang]
        for lang in train["language"]
    ])

    y_train = mlb.transform(train["techniques"])

    assert masks.shape == y_train.shape
    assert not np.any((y_train == 1) & (masks == 0))

    return (
        train["content"].tolist(),
        y_train,
        masks,
        valid["content"].tolist(),
        mlb.transform(valid["techniques"]),
        test["content"].tolist(),
        mlb.transform(test["techniques"])
    )


def predict_probabilities(classifier, X):
    classifier.model.eval()
    probabilities = []

    with torch.inference_mode():
        for i in range(0, len(X), 32):
            inputs = classifier.tokenizer(
                X[i:i+32],
                padding="max_length",
                truncation=True,
                max_length=classifier.max_length,
                return_tensors="pt"
            ).to(classifier.device)

            logits = classifier.model(**inputs).logits

            probabilities.append(
                torch.sigmoid(logits).cpu().numpy()
            )

    return np.concatenate(probabilities)


def evaluate_thresholds(y_true, probabilities):
    val_results = []

    for threshold in np.arange(0.01, 1.0, 0.01):

        y_pred = (probabilities >= threshold).astype(int)

        val_results.append({
            "Threshold": round(float(threshold), 2),
            "Macro-F1": f1_score(
                y_true, y_pred,
                average="macro", zero_division=0
            ),
            "Micro-F1": f1_score(
                y_true, y_pred,
                average="micro", zero_division=0
            ),
            "Exact Match Ratio": accuracy_score(y_true, y_pred),
            "Positive predictions": y_pred.sum()
        })

    val_df = pd.DataFrame(val_results)
    return val_df


class StableXLMClassifier(XLMFineTunedClassifier):

    def fit(self, X, y):
        set_seed(self.seed)
        y_arr = np.asarray(y, dtype=np.float32)

        # Smoothed and capped class weights
        positives = y_arr.sum(axis=0)
        negatives = len(y_arr) - positives

        weights = np.sqrt(
            negatives / np.maximum(positives, 1)
        )
        weights = np.clip(weights, 1.0, 10.0)
        weights[positives == 0] = 1.0

        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                weights, dtype=torch.float32,
                device=self.device
            )
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=y_arr.shape[1],
            problem_type="multi_label_classification"
        ).to(self.device)

        dataset = TextClassificationDataset(
            X, y_arr, self.tokenizer, self.max_length
        )

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed)
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr
        )

        total_steps = len(loader) * self.epochs

        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(0.1 * total_steps), total_steps
        )

        self.model.train()

        for epoch in range(self.epochs):
            epoch_loss = 0

            for batch in loader:
                optimizer.zero_grad()

                inputs = {
                    k: v.to(self.device)
                    for k, v in batch.items()
                }

                labels = inputs.pop("labels")
                logits = self.model(**inputs).logits

                loss = loss_fn(logits, labels)
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=1.0
                )

                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()

            print(
                f"Epoch {epoch + 1}/{self.epochs} | "
                f"Loss: {epoch_loss / len(loader):.4f}",
                flush=True
            )

        return self


class MaskedStableXLMClassifier(StableXLMClassifier):

    def fit(self, X, y, masks):
        set_seed(self.seed)

        y_arr = np.asarray(y, dtype=np.float32)
        masks = np.asarray(masks, dtype=np.float32)

        assert y_arr.shape == masks.shape
        assert len(X) == len(y_arr)
        assert not np.any((y_arr == 1) & (masks == 0))

        # Calculate weights using only annotated labels
        positives = (y_arr * masks).sum(axis=0)
        negatives = ((1 - y_arr) * masks).sum(axis=0)

        weights = np.sqrt(
            negatives / np.maximum(positives, 1)
        )

        weights = np.clip(weights, 1.0, 10.0)
        weights[positives == 0] = 1.0

        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                weights,
                dtype=torch.float32,
                device=self.device
            ),
            reduction="none"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=y_arr.shape[1],
            problem_type="multi_label_classification"
        ).to(self.device)

        # Store labels and masks together
        targets = np.concatenate([y_arr, masks], axis=1)

        dataset = TextClassificationDataset(
            X, targets, self.tokenizer, self.max_length
        )

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed)
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr
        )

        total_steps = len(loader) * self.epochs

        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(0.1 * total_steps), total_steps
        )

        self.model.train()

        for epoch in range(self.epochs):
            epoch_loss = 0

            for batch in loader:
                optimizer.zero_grad()

                inputs = {
                    k: v.to(self.device)
                    for k, v in batch.items()
                }

                targets_batch = inputs.pop("labels")

                labels, label_mask = targets_batch.chunk(2, dim=1)

                logits = self.model(**inputs).logits

                # Mask unavailable annotations
                raw_loss = loss_fn(logits, labels)

                loss = (
                    (raw_loss * label_mask).sum()
                    / label_mask.sum().clamp(min=1)
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=1.0
                )

                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()

            print(
                f"Epoch {epoch + 1}/{self.epochs} | "
                f"Loss: {epoch_loss / len(loader):.4f}",
                flush=True
            )

        return self


def run_final_core_experiment(
    experiment, *, datasets, mlb, final_params, results_dir, techniques
):

    train_langs = experiment["train_languages"]
    test_lang = experiment["test_language"]

    assert experiment["configuration"] == "Core"

    name = (
        f"ST2_Core_{'_'.join(train_langs)}"
        f"_to_{test_lang}_Stable_5epochs"
    )

    output_dir = results_dir / name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Starting: {name}", flush=True)

    X_tr, y_tr, X_val, y_val, X_te, y_te = (
        prepare_lolo_data(experiment, datasets=datasets, mlb=mlb)
    )

    classifier = StableXLMClassifier(**final_params)

    start = time.time()
    classifier.fit(X_tr, y_tr)
    duration = (time.time() - start) / 60

    val_probs = predict_probabilities(classifier, X_val)

    val_df = evaluate_thresholds(y_val, val_probs)

    best = val_df.loc[val_df["Macro-F1"].idxmax()]
    threshold = float(best["Threshold"])

    classifier.threshold = threshold

    print("Selected threshold:", threshold)
    print("Validation Macro-F1:", best["Macro-F1"])

    classifier.save(output_dir)

    val_df.to_csv(
        output_dir / "validation_results.csv", index=False
    )

    meta = {
        "task": "ST2",
        "configuration": "Core",
        "train_languages": train_langs,
        "test_language": test_lang,
        "techniques": techniques,
        "model_params": final_params,
        "loss": "Smoothed Weighted BCE",
        "class_weight_max": 10.0,
        "class_weight_exponent": 0.5,
        "gradient_clipping": 1.0,
        "selected_threshold": threshold,
        "validation_macro_f1": float(best["Macro-F1"]),
        "training_time_minutes": duration
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=4)

    test_probs = predict_probabilities(classifier, X_te)
    y_pred = (test_probs >= threshold).astype(int)

    result = {
        "Task": "ST2",
        "Configuration": "Core",
        "Train languages": " + ".join(train_langs),
        "Test language": test_lang,
        "Loss": "Smoothed Weighted BCE",
        "Epochs": 5,
        "Threshold": threshold,
        "Macro-F1": f1_score(
            y_te, y_pred,
            average="macro", zero_division=0
        ),
        "Micro-F1": f1_score(
            y_te, y_pred,
            average="micro", zero_division=0
        ),
        "Exact Match Ratio": accuracy_score(y_te, y_pred)
    }

    pd.DataFrame([result]).to_csv(
        output_dir / "test_results.csv", index=False
    )

    del classifier
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Completed! Training time: {duration:.2f} min")

    return result


def run_extended_experiment(
    experiment, *, datasets, mlb, core_languages, language_masks, final_params, results_dir,
    techniques, missing_techniques
):

    configuration = experiment["configuration"]
    train_langs = experiment["train_languages"]
    test_lang = experiment["test_language"]

    assert configuration != "Core"

    name = (
        f"ST2_{'_'.join(train_langs)}"
        f"_to_{test_lang}_Stable_5epochs"
    )

    output_dir = results_dir / name

    free_gb = shutil.disk_usage("/kaggle/working").free / 1024**3

    if free_gb < 1.6:
        raise RuntimeError("Not enough disk space!")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Starting: {name}", flush=True)

    X_tr, y_tr, masks, X_val, y_val, X_te, y_te = (
        prepare_extended_lolo_data(
            experiment, datasets=datasets, mlb=mlb,
            core_languages=core_languages, language_masks=language_masks
        )
    )

    classifier = MaskedStableXLMClassifier(**final_params)

    start = time.time()
    classifier.fit(X_tr, y_tr, masks)
    duration = (time.time() - start) / 60

    val_probs = predict_probabilities(classifier, X_val)

    val_df = evaluate_thresholds(y_val, val_probs)

    best = val_df.loc[val_df["Macro-F1"].idxmax()]
    threshold = float(best["Threshold"])

    classifier.threshold = threshold

    print("Selected threshold:", threshold)
    print("Validation Macro-F1:", best["Macro-F1"])

    classifier.save(output_dir)

    val_df.to_csv(
        output_dir / "validation_results.csv", index=False
    )

    meta = {
        "task": "ST2",
        "configuration": configuration,
        "train_languages": train_langs,
        "test_language": test_lang,
        "techniques": techniques,
        "model_params": final_params,
        "loss": "Masked Smoothed Weighted BCE",
        "class_weight_max": 10.0,
        "class_weight_exponent": 0.5,
        "gradient_clipping": 1.0,
        "missing_techniques": {
            lang: sorted(missing_techniques[lang])
            for lang in train_langs
        },
        "selected_threshold": threshold,
        "validation_macro_f1": float(best["Macro-F1"]),
        "training_time_minutes": duration
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=4)

    test_probs = predict_probabilities(classifier, X_te)
    y_pred = (test_probs >= threshold).astype(int)

    result = {
        "Task": "ST2",
        "Configuration": configuration,
        "Train languages": " + ".join(train_langs),
        "Test language": test_lang,
        "Loss": "Masked Smoothed Weighted BCE",
        "Epochs": 5,
        "Threshold": threshold,
        "Macro-F1": f1_score(
            y_te, y_pred, average="macro", zero_division=0
        ),
        "Micro-F1": f1_score(
            y_te, y_pred, average="micro", zero_division=0
        ),
        "Exact Match Ratio": accuracy_score(y_te, y_pred)
    }

    pd.DataFrame([result]).to_csv(
        output_dir / "test_results.csv", index=False
    )

    del classifier
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Completed! Training time: {duration:.2f} min")

    return result
