import itertools
import unittest
from pathlib import Path
import numpy as np
from src.protocol import risk_coverage
from src.published_results import apply_split, load_published


class ReproductionTests(unittest.TestCase):
    def test_ties_match_enumeration(self):
        scores = np.array([3, 2, 2, 2, 1])
        errors = np.array([1, 0, 1, 0, 1])
        curves = [np.cumsum([1, *p, 1]) / np.arange(1, 6)
                  for p in itertools.permutations([0, 1, 0])]
        expected = np.mean(curves, axis=0)
        np.testing.assert_allclose(risk_coverage(scores, errors)[1], expected)
        for p in itertools.permutations(range(5)):
            np.testing.assert_allclose(risk_coverage(scores[list(p)], errors[list(p)])[1], expected)

    def test_unique_and_invalid(self):
        np.testing.assert_allclose(risk_coverage([3, 1, 2], [0, 1, 1])[1], [0, .5, 2/3])
        for scores, errors in [([], []), ([1], [0, 1]), ([float("nan")], [0]), ([1], [2])]:
            with self.assertRaises(ValueError):
                risk_coverage(scores, errors)

    def test_release_and_split(self):
        root = Path(__file__).resolve().parents[1] / "outputs/phase2"
        for retriever in ("bm25", "colpali", "nemotron"):
            for seed in range(3):
                items = load_published(root, retriever, seed)
                self.assertEqual(len(items), 120)
                self.assertEqual(sum(r["split"] == "test" for r in items), 80)
        benchmark = [{"id": str(i), "answerability": "answerable", "split": "validation" if i < 40 else "test"} for i in range(120)]
        items = [dict(r, split="") for r in benchmark]
        apply_split(items, benchmark)
        self.assertEqual(items, benchmark)
        items[0]["split"] = "test"
        with self.assertRaises(ValueError):
            apply_split(items, benchmark)


if __name__ == "__main__":
    unittest.main()
