import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup


def set_seed(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TextClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = list(texts)
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float)
        return item


class XLMFineTunedClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
            self,
            model_name="xlm-roberta-base",
            multilabel=False,
            epochs=10,
            batch_size=16,
            lr=2e-5,
            max_length=160,
            threshold=0.3,
            device=None,
            seed=42
    ):
        self.model_name = model_name
        self.multilabel = multilabel
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.max_length = max_length
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed

    def _predict_probs(self, X):
        dataset = TextClassificationDataset(X, None, self.tokenizer, self.max_length)
        loader = DataLoader(dataset, batch_size=self.batch_size * 2, shuffle=False)

        self.model.eval()
        all_probs = []
        with torch.inference_mode():
            for batch in loader:
                inputs = {k: v.to(self.device) for k, v in batch.items()}
                logits = self.model(**inputs).logits
                probs = torch.sigmoid(logits).cpu().numpy()
                all_probs.append(probs)

        return np.vstack(all_probs)

    def fit(self, X, y, X_valid=None, y_valid=None):
        set_seed(self.seed)
        y_arr = np.array(y)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        num_labels = y_arr.shape[1]

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=num_labels,
            problem_type="multi_label_classification"
        ).to(self.device)

        g = torch.Generator()
        g.manual_seed(self.seed)

        dataset = TextClassificationDataset(X, y_arr, self.tokenizer, self.max_length)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=g)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        total_steps = len(loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

        best_val_f1 = -1.0
        best_state_dict = None

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            total_loss = 0.0

            for batch in loader:
                optimizer.zero_grad()
                inputs = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**inputs)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            avg_loss = total_loss / max(1, len(loader))

            if X_valid is not None and y_valid is not None:
                val_probs = self._predict_probs(X_valid)
                val_preds = (val_probs >= self.threshold).astype(int)

                if not self.multilabel:
                    val_preds_eval = val_preds.ravel()
                    val_f1 = f1_score(y_valid, val_preds_eval, average="binary", zero_division=0.0)
                else:
                    val_f1 = f1_score(y_valid, val_preds, average="macro", zero_division=0.0)

                max_p = float(val_probs.max())
                pred_ones = int(val_preds.sum())
                print(
                    f"Epoch {epoch}/{self.epochs} | "
                    f"train_loss={avg_loss:.4f} | "
                    f"val_f1={val_f1:.4f} | "
                    f"max_prob={max_p:.3f} | "
                    f"pred_ones={pred_ones}"
                )

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_state_dict = copy.deepcopy({k: v.cpu() for k, v in self.model.state_dict().items()})
            else:
                print(f"Epoch {epoch}/{self.epochs} | train_loss={avg_loss:.4f}")

        if best_state_dict is not None:
            print(f"Restoring best model weights (best val_f1={best_val_f1:.4f})")
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state_dict.items()})

        return self

    def predict(self, X):
        probs = self._predict_probs(X)
        result = (probs >= self.threshold).astype(int)
        return result.ravel() if not self.multilabel else result

    def save(self, save_path: Path):
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)

    def cleanup(self):
        if hasattr(self, "model") and self.model is not None:
            self.model.to("cpu")
            del self.model
            self.model = None
        if hasattr(self, "tokenizer") and self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None


# =============================================================================
# V2: poprawiony fine-tuning (BCE / ważone BCE / ASL, selekcja epoki po macro-AP,
#     progi per etykieta strojone na valid, osobny LR głowy, early stopping,
#     maskowanie nieanotowanych etykiet, dynamiczny padding)
# =============================================================================

class _DynamicPaddingDataset(Dataset):

    def __init__(self, texts, tokenizer, max_length, labels=None, masks=None):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.float32)
        self.masks = None if masks is None else np.asarray(masks, dtype=np.float32)

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        if self.masks is not None:
            item["label_mask"] = self.masks[idx]
        return item


def _make_collate(tokenizer):
    def collate(batch):
        labels = [b.pop("labels") for b in batch] if "labels" in batch[0] else None
        masks = [b.pop("label_mask") for b in batch] if "label_mask" in batch[0] else None
        out = tokenizer.pad(batch, return_tensors="pt")
        if labels is not None:
            out["labels"] = torch.tensor(np.stack(labels), dtype=torch.float)
        if masks is not None:
            out["label_mask"] = torch.tensor(np.stack(masks), dtype=torch.float)
        return out

    return collate


def asymmetric_loss(logits, targets, gamma_pos=0.0, gamma_neg=4.0, clip=0.05, eps=1e-8):
    """
    Asymmetric Loss (Ridnik et al., 2021), wersja elementwise (bez redukcji).
    - pozytywy: BCE (gamma_pos=0), więc rzadki sygnał nie jest tłumiony,
    - negatywy: focusing (gamma_neg) + probability shifting (clip): negatywy z p < clip
      nie dają żadnego gradientu, łatwe negatywy są silnie wygaszane.
    """
    xs_pos = torch.sigmoid(logits)
    xs_neg = 1.0 - xs_pos
    if clip is not None and clip > 0:
        xs_neg = (xs_neg + clip).clamp(max=1.0)

    loss_pos = targets * torch.log(xs_pos.clamp(min=eps))
    loss_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=eps))
    loss = loss_pos + loss_neg

    if gamma_pos > 0 or gamma_neg > 0:
        pt = xs_pos * targets + xs_neg * (1.0 - targets)
        gamma = gamma_pos * targets + gamma_neg * (1.0 - targets)
        loss = loss * torch.pow(1.0 - pt, gamma)

    return -loss


def threshold_grid() -> np.ndarray:
    return np.unique(np.round(np.concatenate([
        np.arange(0.01, 0.10, 0.005),
        np.arange(0.10, 0.951, 0.01),
    ]), 4))


def _best_threshold_plateau(scores: np.ndarray, grid: np.ndarray):
    """Zwraca (próg, wynik). Przy remisie bierze środek plateau maksimum (stabilniej niż pierwszy/ostatni)."""
    best = scores.max()
    idx = np.flatnonzero(np.isclose(scores, best, atol=1e-9))
    return float(grid[idx[len(idx) // 2]]), float(best)


def tune_label_thresholds(y_true: np.ndarray, probs: np.ndarray, min_positives: int = 5):
    """
    Progi per etykieta maksymalizujące F1 na valid.
    Etykiety z < min_positives pozytywami na valid dostają próg globalny
    (jeden wspólny próg maksymalizujący macro-F1 wszystkich etykiet).
    Zwraca (thresholds, global_threshold, methods).
    """
    grid = threshold_grid()
    n_labels = y_true.shape[1]

    global_scores = np.array([
        f1_score(y_true, (probs >= t).astype(int), average="macro", zero_division=0.0) for t in grid
    ])
    global_th, _ = _best_threshold_plateau(global_scores, grid)

    thresholds = np.full(n_labels, global_th, dtype=float)
    methods = ["global"] * n_labels
    for k in range(n_labels):
        if int(y_true[:, k].sum()) < min_positives:
            continue
        scores = np.array([
            f1_score(y_true[:, k], (probs[:, k] >= t).astype(int), zero_division=0.0) for t in grid
        ])
        if scores.max() <= 0.0:
            continue
        thresholds[k], _ = _best_threshold_plateau(scores, grid)
        methods[k] = "per_label"
    return thresholds, global_th, methods


def macro_average_precision(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Macro-AP (PR-AUC) po etykietach, które mają >= 1 pozytyw. Nie zależy od progu."""
    cols = [k for k in range(y_true.shape[1]) if y_true[:, k].sum() > 0]
    if not cols:
        return 0.0
    return float(np.mean([average_precision_score(y_true[:, k], probs[:, k]) for k in cols]))


class XLMFineTunedClassifierV2(BaseEstimator, ClassifierMixin):
    """
    Poprawiona wersja XLMFineTunedClassifier.

    Różnice względem V1:
      * loss: "bce" | "asl"; dla BCE opcjonalnie pos_weight="sqrt" -> clip(sqrt(neg/pos), 1, pos_weight_max),
      * selekcja epoki po metryce niezależnej od stałego progu:
          multilabel -> "macro_ap" (domyślnie) lub "macro_f1_tuned",
          binarnie   -> "macro_f1_tuned" (Macro-F1 po klasach 0/1 z progiem strojonym na valid)
                        lub "pos_f1_tuned" (F1 klasy pozytywnej -- oficjalna metryka ST1);
        najlepszy wynik inicjalizowany -inf (koniec z przywracaniem 1. epoki),
      * early stopping (patience) + scheduler liniowy z warmupem,
      * osobny LR dla głowy klasyfikacyjnej (head_lr), weight decay bez biasów/LayerNorm, gradient clipping,
      * po treningu: progi per etykieta strojone na valid w najlepszej epoce (self.thresholds_),
      * maska etykiet (train_mask) w stracie: etykiety nieanotowane w danym źródle nie dają gradientu,
      * dynamiczny padding (szybciej, wynik bez zmian),
      * historia treningu (self.history_) do diagnostyki.
    """

    def __init__(
            self,
            model_name="xlm-roberta-base",
            multilabel=True,
            loss="bce",
            pos_weight=None,
            pos_weight_max=10.0,
            asl_gamma_pos=0.0,
            asl_gamma_neg=4.0,
            asl_clip=0.05,
            epochs=15,
            patience=3,
            batch_size=16,
            lr=2e-5,
            head_lr=1e-3,
            weight_decay=0.01,
            warmup_ratio=0.1,
            grad_clip=1.0,
            max_length=160,
            selection_metric=None,
            min_positives_threshold=5,
            device=None,
            seed=42,
            verbose=True,
    ):
        self.model_name = model_name
        self.multilabel = multilabel
        self.loss = loss
        self.pos_weight = pos_weight
        self.pos_weight_max = pos_weight_max
        self.asl_gamma_pos = asl_gamma_pos
        self.asl_gamma_neg = asl_gamma_neg
        self.asl_clip = asl_clip
        self.epochs = epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.head_lr = head_lr
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.grad_clip = grad_clip
        self.max_length = max_length
        self.selection_metric = selection_metric
        self.min_positives_threshold = min_positives_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.verbose = verbose

    # ------------------------------------------------------------------ utils
    def _selection_metric(self):
        if self.selection_metric is not None:
            return self.selection_metric
        return "macro_ap" if self.multilabel else "macro_f1_tuned"

    def _compute_loss(self, logits, labels, label_mask):
        if self.loss == "bce":
            elem = F.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=self._pos_weight_t, reduction="none"
            )
        elif self.loss == "asl":
            elem = asymmetric_loss(
                logits, labels,
                gamma_pos=self.asl_gamma_pos, gamma_neg=self.asl_gamma_neg, clip=self.asl_clip
            )
        else:
            raise ValueError(f"Nieznana funkcja straty: {self.loss}")
        if label_mask is None:
            return elem.mean()
        return (elem * label_mask).sum() / label_mask.sum().clamp(min=1.0)

    def _build_optimizer(self):
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = {"enc_decay": [], "enc_nodecay": [], "head_decay": [], "head_nodecay": []}
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            part = "head" if name.startswith("classifier.") else "enc"
            decay = "nodecay" if any(nd in name for nd in no_decay) else "decay"
            groups[f"{part}_{decay}"].append(p)
        head_lr = self.head_lr if self.head_lr is not None else self.lr
        param_groups = [
            {"params": groups["enc_decay"], "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": groups["enc_nodecay"], "lr": self.lr, "weight_decay": 0.0},
            {"params": groups["head_decay"], "lr": head_lr, "weight_decay": self.weight_decay},
            {"params": groups["head_nodecay"], "lr": head_lr, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW([g for g in param_groups if g["params"]])

    def _loader(self, X, y=None, masks=None, shuffle=False, batch_size=None, generator=None):
        ds = _DynamicPaddingDataset(X, self.tokenizer, self.max_length, labels=y, masks=masks)
        return DataLoader(
            ds, batch_size=batch_size or self.batch_size, shuffle=shuffle,
            generator=generator, collate_fn=_make_collate(self.tokenizer)
        )

    def predict_proba(self, X):
        X = list(X)
        if len(X) == 0:
            return np.empty((0, self.num_labels_))
        loader = self._loader(X, batch_size=self.batch_size * 4)
        self.model.eval()
        out = []
        with torch.inference_mode():
            for batch in loader:
                inputs = {k: v.to(self.device) for k, v in batch.items()}
                out.append(torch.sigmoid(self.model(**inputs).logits).float().cpu().numpy())
        return np.vstack(out)

    # alias zgodny z kodem ST1 (get_cls_probabilities szuka _predict_probs)
    def _predict_probs(self, X):
        return self.predict_proba(X)

    def _evaluate_epoch(self, y_val, probs):
        """Zwraca (metryki walidacyjne, progi strojone na tym valid, metody doboru progów)."""
        if self.multilabel:
            th, global_th, methods = tune_label_thresholds(y_val, probs, self.min_positives_threshold)
            preds = (probs >= th).astype(int)
            return {
                "macro_ap": macro_average_precision(y_val, probs),
                "macro_f1_tuned": f1_score(y_val, preds, average="macro", zero_division=0.0),
                "micro_f1_tuned": f1_score(y_val, preds, average="micro", zero_division=0.0),
                "macro_f1_at_0.3": f1_score(y_val, (probs >= 0.3).astype(int), average="macro", zero_division=0.0),
                "global_threshold": global_th,
                "mean_prob": float(probs.mean()),
                "pred_ones": int(preds.sum()),
            }, th, methods
        p = probs.ravel()
        y = np.asarray(y_val).ravel()
        grid = threshold_grid()
        macro_scores = np.array([f1_score(y, (p >= t).astype(int), average="macro", zero_division=0.0) for t in grid])
        pos_scores = np.array([f1_score(y, (p >= t).astype(int), average="binary", zero_division=0.0) for t in grid])
        macro_th, macro_best = _best_threshold_plateau(macro_scores, grid)
        pos_th, pos_best = _best_threshold_plateau(pos_scores, grid)
        # The threshold is tuned for the same metric that selects the epoch:
        #   "macro_f1_tuned" (default) -> Macro-F1 over classes 0/1,
        #   "pos_f1_tuned"             -> F1 of the positive class (official ST1 metric).
        th = pos_th if self._selection_metric() == "pos_f1_tuned" else macro_th
        return {
            "macro_f1_tuned": macro_best,
            "pos_f1_tuned": pos_best,
            "macro_ap": float(average_precision_score(y, p)) if y.sum() > 0 else 0.0,
            "macro_f1_at_0.3": f1_score(y, (p >= 0.3).astype(int), average="macro", zero_division=0.0),
            "global_threshold": th,
            "mean_prob": float(p.mean()),
            "pred_ones": int((p >= th).sum()),
        }, np.array([th]), ["tuned"]

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, X_valid=None, y_valid=None, train_mask=None):
        set_seed(self.seed)
        X = list(X)
        y_arr = np.asarray(y, dtype=np.float32)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        self.num_labels_ = y_arr.shape[1]
        if train_mask is not None:
            train_mask = np.asarray(train_mask, dtype=np.float32)
            assert train_mask.shape == y_arr.shape, "train_mask must have the same shape as y"
            assert not np.any((y_arr == 1) & (train_mask == 0)), "The mask zeroes out a positive label"

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=self.num_labels_, problem_type="multi_label_classification"
        ).to(self.device)

        # pos_weight (tylko BCE): liczony wyłącznie na train i tylko z anotowanych pozycji
        self._pos_weight_t = None
        self.pos_weight_values_ = None
        if self.loss == "bce" and self.pos_weight == "sqrt":
            m = train_mask if train_mask is not None else np.ones_like(y_arr)
            pos = (y_arr * m).sum(axis=0)
            neg = ((1 - y_arr) * m).sum(axis=0)
            w = np.clip(np.sqrt(neg / np.maximum(pos, 1.0)), 1.0, self.pos_weight_max)
            w[pos == 0] = 1.0
            self.pos_weight_values_ = w
            self._pos_weight_t = torch.tensor(w, dtype=torch.float, device=self.device)
        elif self.pos_weight not in (None, "none"):
            raise ValueError("pos_weight: None/'none' or 'sqrt' (only for loss='bce')")

        g = torch.Generator()
        g.manual_seed(self.seed)
        loader = self._loader(X, y_arr, train_mask, shuffle=True, generator=g)

        optimizer = self._build_optimizer()
        total_steps = len(loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(self.warmup_ratio * total_steps), total_steps)

        has_val = X_valid is not None and y_valid is not None
        y_val = None
        if has_val:
            X_valid = list(X_valid)
            y_val = np.asarray(y_valid)
            if y_val.ndim == 1 and self.multilabel:
                y_val = y_val.reshape(-1, 1)
        sel = self._selection_metric()

        best_score = -np.inf
        best_state, best_epoch = None, None
        # Próg zastępczy (gdy brak valid do strojenia) -- spójny z V1
        self.thresholds_ = np.full(self.num_labels_, 0.3)
        self.threshold_methods_ = ["default_0.3"] * self.num_labels_
        self.threshold_val_positives_ = None  # liczba pozytywów per etykieta na valid (najlepsza epoka)
        self.threshold_val_f1_ = None  # F1 per etykieta na valid przy dobranym progu
        self.history_ = []
        epochs_no_improve = 0

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            total_loss = 0.0
            for batch in loader:
                optimizer.zero_grad()
                labels = batch.pop("labels").to(self.device)
                label_mask = batch.pop("label_mask").to(self.device) if "label_mask" in batch else None
                inputs = {k: v.to(self.device) for k, v in batch.items()}
                logits = self.model(**inputs).logits
                loss = self._compute_loss(logits, labels, label_mask)
                loss.backward()
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()
            record = {"epoch": epoch, "train_loss": total_loss / max(1, len(loader))}

            if has_val:
                probs = self.predict_proba(X_valid)
                metrics, th, methods = self._evaluate_epoch(y_val, probs)
                record.update(metrics)
                score = metrics[sel]
                improved = score > best_score + 1e-6
                if improved:
                    best_score, best_epoch = score, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    self.thresholds_, self.threshold_methods_ = np.asarray(th, dtype=float), list(methods)
                    y2 = y_val.reshape(len(y_val), -1)
                    p2 = (probs.reshape(len(probs), -1) >= self.thresholds_).astype(int)
                    self.threshold_val_positives_ = y2.sum(axis=0).astype(int).tolist()
                    self.threshold_val_f1_ = [
                        float(f1_score(y2[:, k], p2[:, k], zero_division=0.0)) for k in range(y2.shape[1])
                    ]
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                record["selected"] = bool(improved)
            self.history_.append(record)
            if self.verbose:
                print(" | ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()
                ), flush=True)

            if has_val and self.patience and epochs_no_improve >= self.patience:
                if self.verbose:
                    print(f"Early stopping after epoch {epoch} (no improvement in {sel} for {self.patience} epochs)")
                break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
            if self.verbose:
                print(f"Restored epoch {best_epoch} ({sel}={best_score:.4f})")
        self.best_epoch_ = best_epoch
        self.best_score_ = None if best_epoch is None else float(best_score)
        return self

    # --------------------------------------------------------------- predict
    def predict(self, X):
        probs = self.predict_proba(X)
        result = (probs >= self.thresholds_).astype(int)
        return result if self.multilabel else result.ravel()

    def save(self, save_path: Path):
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        meta = {
            "params": {k: v for k, v in self.get_params().items() if k != "device"},
            "thresholds": [float(t) for t in self.thresholds_],
            "threshold_methods": list(self.threshold_methods_),
            "threshold_val_positives": self.threshold_val_positives_,
            "threshold_val_f1": self.threshold_val_f1_,
            "pos_weight_values": None if self.pos_weight_values_ is None else [float(w) for w in
                                                                               self.pos_weight_values_],
            "best_epoch": self.best_epoch_,
            "best_score": self.best_score_,
            "history": self.history_,
        }
        with open(save_path / "v2_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=float)

    @classmethod
    def load(cls, path: Path, device=None):
        path = Path(path)
        with open(path / "v2_meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        params = dict(meta["params"])
        params["model_name"] = str(path)
        clf = cls(device=device, **params)
        clf.tokenizer = AutoTokenizer.from_pretrained(path)
        clf.model = AutoModelForSequenceClassification.from_pretrained(path).to(clf.device)
        clf.model.eval()
        clf.thresholds_ = np.asarray(meta["thresholds"], dtype=float)
        clf.threshold_methods_ = meta["threshold_methods"]
        clf.threshold_val_positives_ = meta.get("threshold_val_positives")
        clf.threshold_val_f1_ = meta.get("threshold_val_f1")
        clf.num_labels_ = len(clf.thresholds_)
        clf.pos_weight_values_ = meta.get("pos_weight_values")
        clf.best_epoch_, clf.best_score_, clf.history_ = meta["best_epoch"], meta["best_score"], meta["history"]
        return clf

    def cleanup(self):
        if getattr(self, "model", None) is not None:
            self.model.to("cpu")
            del self.model
            self.model = None
        if getattr(self, "tokenizer", None) is not None:
            del self.tokenizer
            self.tokenizer = None
