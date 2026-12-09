import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from clickbait.config import load_config
from clickbait.embeddings import EMBEDDING_DIM, encoding_spec, save_embeddings
from clickbait.evaluation import evaluate_frozen_test
from clickbait.metrics import evaluate_split
from clickbait.splits import SplitManifest, write_manifest
from scripts import evaluate_test, train_validation


class FrozenEvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg = load_config()
        self.cfg["paths"]["results"] = "results/validation"
        self.cfg["grid_search"]["C"] = [0.01, 1.0, 100.0]
        self.cfg["embedding_model"] = "fixture-model"
        self.cfg["embeddings"]["revision"] = "fixture"

        rng = np.random.default_rng(7)
        labels = np.tile([0, 0, 0, 1], 18)
        self.posts = pd.DataFrame({
            "post_id": [f"post-{i:03}" for i in range(72)],
            "post_text": [
                f"{'YOU will not believe these 5 secrets!' if y else 'City council minutes summary'} item {i}"
                for i, y in enumerate(labels)
            ],
            "label": labels,
        })
        self.vectors = rng.normal(scale=0.05, size=(72, EMBEDDING_DIM)).astype(np.float32)
        self.vectors[:, 0] += 1.5 * (2 * labels - 1)
        self.vectors /= np.linalg.norm(self.vectors, axis=1, keepdims=True)

        perm = rng.permutation(72)
        self.train_idx, self.val_idx, self.test_idx = perm[:44], perm[44:58], perm[58:]
        self.manifest = SplitManifest(
            "fixture", "temporal",
            self.posts.iloc[self.train_idx]["post_id"].tolist(),
            self.posts.iloc[self.val_idx]["post_id"].tolist(),
            self.posts.iloc[self.test_idx]["post_id"].tolist(),
            {"group_ids": {pid: f"g-{pid}" for pid in self.posts["post_id"]}},
        )
        write_manifest(self.manifest, self.root / self.cfg["paths"]["splits"])
        self.source = self.root / self.cfg["paths"]["data_processed"] / "posts.parquet"
        self.source.parent.mkdir(parents=True)
        self.posts.iloc[rng.permutation(72)].to_parquet(self.source, index=False)
        self.cache_dir = self.root / "cache" / "embeddings"
        order = rng.permutation(72)
        save_embeddings(self.cache_dir, self.posts.iloc[order], self.vectors[order], encoding_spec(self.cfg))
        (self.root / "uv.lock").write_text("fixture lock\n")

        for system in ("A", "B", "C"):
            with (
                patch.object(train_validation, "repo_root", return_value=self.root),
                patch.object(train_validation, "load_config", return_value=self.cfg),
                patch("sys.argv", ["scripts/train_validation.py", "--system", system, "--split", "fixture"]),
                patch.object(train_validation.subprocess, "check_output", side_effect=["fixture-rev\n", ""]),
                redirect_stdout(io.StringIO()),
            ):
                train_validation.main()

    def test_end_to_end_frozen_test_and_verify_reload(self):
        with (
            patch.object(evaluate_test, "repo_root", return_value=self.root),
            patch.object(evaluate_test, "load_config", return_value=self.cfg),
            patch("sys.argv", ["scripts/evaluate_test.py", "--split", "fixture"]),
            patch.object(evaluate_test.subprocess, "check_output", side_effect=["fixture-rev\n", ""]),
            redirect_stdout(io.StringIO()),
        ):
            evaluate_test.main()

        summary_path = self.root / "results/test/abc_fixture_test.json"
        summary = json.loads(summary_path.read_text())
        self.assertEqual(summary["evaluation_partition"], "test")
        self.assertEqual(summary["n_test"], len(self.test_idx))
        self.assertIn("hardware", summary)
        self.assertGreater(summary["peak_rss_bytes"], 0)
        self.assertIn("delta_macro_f1_C_minus_B", summary)
        self.assertIn("delta_macro_f1_C_minus_B", summary["supplementary_val_threshold"])
        self.assertIn("delta_macro_f1_C_minus_B", summary["supplementary_equalized_scaling"])
        self.assertEqual(sum(summary["disagreements_C_vs_B"].values()), len(self.test_idx))

        preds = pd.read_parquet(self.root / summary["predictions"])
        self.assertEqual(preds["post_id"].tolist(), self.manifest.test_ids)
        for s in ("A", "B", "C"):
            expected = evaluate_split(
                preds["y_true"].to_numpy(), preds[f"p_clickbait_{s}"].to_numpy(), preds[f"y_pred_{s}"].to_numpy()
            )
            self.assertEqual(summary["systems"][s]["test"], expected)

        with (
            patch.object(evaluate_test, "repo_root", return_value=self.root),
            patch.object(evaluate_test, "load_config", return_value=self.cfg),
            patch("sys.argv", ["scripts/evaluate_test.py", "--split", "fixture", "--verify"]),
            redirect_stdout(io.StringIO()),
        ):
            evaluate_test.main()

    def test_tampered_model_is_rejected(self):
        model_path = self.root / "results/validation/runs/b_fixture_validation/model.pkl"
        model_path.write_bytes(model_path.read_bytes() + b"tamper")
        with self.assertRaisesRegex(ValueError, "model_sha256"):
            evaluate_frozen_test(self.root, self.cfg, "fixture", systems=("B",))

    def test_tampered_validation_predictions_is_rejected(self):
        val_path = self.root / "results/validation/runs/c_fixture_validation/validation_predictions.parquet"
        val_path.write_bytes(val_path.read_bytes() + b"tamper")
        with self.assertRaisesRegex(ValueError, "validation_predictions_sha256"):
            evaluate_frozen_test(self.root, self.cfg, "fixture", systems=("C",))

    def test_tampered_manifest_hash_is_rejected(self):
        manifest_path = self.root / self.cfg["paths"]["splits"] / "fixture.json"
        manifest_path.write_text(manifest_path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "manifest_sha256"):
            evaluate_frozen_test(self.root, self.cfg, "fixture", systems=("A",))

    def test_validation_summary_includes_hardware_rss_and_c_cue_weights(self):
        c_summary = json.loads((self.root / "results/validation/system_c_fixture_validation.json").read_text())
        self.assertIn("hardware", c_summary)
        self.assertGreater(c_summary["peak_rss_bytes"], 0)
        self.assertEqual(len(c_summary["cue_weights"]), 12)
        self.assertIn("validation_predictions_sha256", c_summary)
        self.assertIn("predicted_positive_rate", c_summary["validation"])
        self.assertIn("positive_rate", c_summary["validation"])


if __name__ == "__main__":
    unittest.main()
