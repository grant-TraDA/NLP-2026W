import pytest

from src.layout.detect import Box
from src.layout.evaluate import evaluate_pages, iou, match_coverage, match_iou

GOLD = [Box(0, 0, 100, 30), Box(0, 100, 100, 30)]


def test_iou():
    assert iou(Box(0, 0, 10, 10), Box(0, 0, 10, 10)) == 1
    assert iou(Box(0, 0, 10, 10), Box(5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert iou(Box(0, 0, 10, 10), Box(20, 20, 5, 5)) == 0


def test_iou_matching_is_one_to_one():
    pred = [Box(0, 0, 100, 30), Box(1, 1, 100, 30), Box(500, 500, 10, 10)]
    assert match_iou(pred, GOLD) == (1, 3, 2)


def test_coverage_accepts_split_decks():
    # headline 1 detected as three lines (IoU 1/3 each), headline 2 missed, one false alarm
    pred = [Box(0, 0, 100, 10), Box(0, 10, 100, 10), Box(0, 20, 100, 10), Box(300, 300, 50, 50)]
    assert match_iou(pred, GOLD)[0] == 0                      # strict: none match
    assert match_coverage(pred, GOLD, cover=0.6) == (3, 4, 1, 2)


def test_evaluate_pages_perfect_and_ci():
    res = evaluate_pages([(GOLD, GOLD)] * 5, n_boot=50)
    for k in ("iou_precision", "iou_recall", "cov_f1"):
        assert res[k] == (1.0, 1.0, 1.0)
    assert res["pages"] == 5 and res["n_gold"] == 10


def test_evaluate_pages_empty_prediction():
    res = evaluate_pages([([], GOLD)], n_boot=10)
    assert res["iou_recall"][0] == 0 and res["iou_f1"][0] == 0
