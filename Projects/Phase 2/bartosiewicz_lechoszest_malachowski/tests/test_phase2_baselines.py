from __future__ import annotations

import unittest

import numpy as np

from src.run_baselines import (
    HeadTailTokenizedDataset,
    aggregate_seed_runs,
    evaluate_probabilities,
    paired_bootstrap_ci,
)
from src.run_eda import extract_domain, length_quantiles, normalise_url, word_shingles


class DummyTokenizer:
    cls_token_id = 0
    sep_token_id = 2
    pad_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False, truncation: bool = False) -> list[int]:
        return [10 + i for i in range(len(text.split()))]


class EdaHelpersTests(unittest.TestCase):
    def test_domain_and_url_normalisation(self) -> None:
        self.assertEqual(extract_domain("https://www.APNews.com/article/xyz"), "apnews.com")
        self.assertEqual(normalise_url("https://www.bbc.com/news/123/"), "bbc.com/news/123")

    def test_word_shingles_and_quantiles(self) -> None:
        sh = word_shingles("One two three four five", k=4)
        self.assertEqual(sh, {"one two three four", "two three four five"})
        q = length_quantiles([100, 400, 600], [500, 2000, 3000])
        self.assertEqual(q["count"], 3)
        self.assertEqual(q["words_median"], 400.0)
        self.assertAlmostEqual(q["gt_380_words_pct"], 66.67, places=2)


class BaselinesHelpersTests(unittest.TestCase):
    def test_head_tail_windowing_preserves_start_and_end_tokens(self) -> None:
        tok = DummyTokenizer()
        long_text = " ".join(f"w{i}" for i in range(600))
        ds = HeadTailTokenizedDataset(
            [long_text, "short text"],
            np.array([1, 0]),
            tok,
            max_length=16,
            head_tokens=8,
            tail_tokens=6,
        )
        first = ds[0]
        self.assertEqual(tuple(first["input_ids"].shape), (16,))
        self.assertEqual(int(first["input_ids"][0]), 0)
        self.assertEqual(int(first["input_ids"][-1]), 2)
        # First inner token = 10, last inner token of 600 words = 609
        self.assertEqual(int(first["input_ids"][1]), 10)
        self.assertEqual(int(first["input_ids"][-2]), 609)

        second = ds[1]
        self.assertEqual(int(second["attention_mask"].sum()), 4)

    def test_evaluate_aggregate_and_bootstrap(self) -> None:
        y = np.array([0, 0, 1, 1])
        probs_a = np.array([0.2, 0.6, 0.4, 0.9])
        probs_b = np.array([0.1, 0.2, 0.8, 0.9])
        ev_a = evaluate_probabilities(y, probs_a, threshold=0.5)
        ev_b = evaluate_probabilities(y, probs_b, threshold=0.5)
        self.assertLess(ev_a["positive_f1"], ev_b["positive_f1"])

        agg = aggregate_seed_runs([ev_a, ev_b])
        self.assertEqual(agg["n_seeds"], 2)
        self.assertGreater(agg["positive_f1_std"], 0.0)

        ci = paired_bootstrap_ci(y, (probs_a >= 0.5).astype(int), (probs_b >= 0.5).astype(int), n_boot=200)
        self.assertAlmostEqual(ci["observed_delta_pos_f1"], ev_b["positive_f1"] - ev_a["positive_f1"])


if __name__ == "__main__":
    unittest.main()
