from __future__ import annotations

import unittest

import pandas as pd

from src.run_poc import compute_metrics, validate_splits


def make_frame(ids: list[int], labels: list[str], texts: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"article_id": ids, "label": labels, "content": texts})


class ValidateSplitsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.splits = {
            "train": make_frame(
                [1, 2],
                ["Disinformation", "Credible information"],
                ["training positive", "training negative"],
            ),
            "validation": make_frame(
                [3, 4],
                ["Credible information", "Disinformation"],
                ["validation negative", "validation positive"],
            ),
            "test": make_frame(
                [5, 6],
                ["Disinformation", "Credible information"],
                ["test positive", "test negative"],
            ),
        }

    def test_valid_splits_return_zero_overlap_audit(self) -> None:
        audit = validate_splits(self.splits)
        self.assertEqual(audit["splits"]["train"]["rows"], 2)
        self.assertEqual(
            audit["cross_split"]["train__test"]["overlapping_ids"], 0
        )

    def test_cross_split_id_overlap_is_rejected(self) -> None:
        self.splits["test"].loc[0, "article_id"] = 1
        with self.assertRaisesRegex(ValueError, "overlapping IDs"):
            validate_splits(self.splits)

    def test_normalised_text_overlap_is_rejected(self) -> None:
        self.splits["test"].loc[0, "content"] = "  TRAINING   POSITIVE "
        with self.assertRaisesRegex(ValueError, "exact text overlaps"):
            validate_splits(self.splits)

    def test_unknown_label_is_rejected(self) -> None:
        self.splits["test"].loc[0, "label"] = "Unknown"
        with self.assertRaisesRegex(ValueError, "unknown labels"):
            validate_splits(self.splits)


class MetricsTests(unittest.TestCase):
    def test_positive_class_metrics_use_disinformation_as_one(self) -> None:
        y_true = pd.Series([0, 0, 1, 1])
        probabilities = pd.Series([0.1, 0.8, 0.7, 0.9]).to_numpy()
        metrics, predictions = compute_metrics(y_true, probabilities, threshold=0.5)

        self.assertAlmostEqual(metrics["positive_precision"], 2 / 3)
        self.assertAlmostEqual(metrics["positive_recall"], 1.0)
        self.assertAlmostEqual(metrics["positive_f1"], 0.8)
        self.assertEqual(metrics["confusion_matrix"]["values"], [[1, 1], [0, 2]])
        self.assertEqual(predictions.tolist(), [0, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
