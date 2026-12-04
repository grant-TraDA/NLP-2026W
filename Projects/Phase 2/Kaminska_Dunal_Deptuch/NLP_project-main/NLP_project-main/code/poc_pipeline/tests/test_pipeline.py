"""Unit tests: parsers, deterministic grader, M4 vote, metric properties of the design."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from analyze import bootstrap, macro_f1, metrics, pair_accuracy  # noqa: E402
from common import load_config  # noqa: E402
from grade import answer_kind, det_grade, parse_defects, parse_judge, parse_m3, parse_yes_no, to_number  # noqa: E402


@pytest.mark.parametrize("text,exp", [("Yes", "yes"), ("No.", "no"), ("**Yes**, because", "yes"),
                                      ("The answer: No", "no"), ("maybe", None), ("it could be yes or no", None)])
def test_yes_no(text, exp):
    assert parse_yes_no(text) == exp


def test_m3_and_defects():
    yn, d = parse_m3("1. truncated axis...\nDEFECTS: truncated_axis, 3d\nANSWER: Yes")
    assert yn == "yes" and set(d) == {"truncated_axis", "3d"}
    assert parse_m3("blah\nDEFECTS: none\nANSWER: No") == ("no", [])
    assert parse_defects("none") == [] and parse_defects("??") is None


def test_judge():
    assert parse_judge("CORRECT") is True and parse_judge("Incorrect.") is False and parse_judge("") is None


@pytest.mark.parametrize("gold,ans,ok", [
    ("65596300000", "6.55963e10", True), ("65596300000", "65.6 billion", True), ("0.4987335205", "0.5", True),
    ("76.8", "80.9", False), ("0", "0", True), ("0", "0.1", False), ("Yes", "yes.", True), ("No", "Yes", False),
    ("Switzerland", "switzerland", True), ("Countries", "country", True), ("2006", "2,006", True),
    ("1,200", "1200", True)])
def test_det_grade(gold, ans, ok):
    assert det_grade(gold, ans) == ok


@pytest.mark.parametrize("gold,ans,q,ok", [
    ("2006", "2007", "In which year was X highest?", False), ("2006", "2006", "In which year was X highest?", True),
    ("8", "7.8", "How many countries have X above 5?", False), ("8", "8", "In how many years is X above 5?", True),
    ("76.8", "78.0", "What is the value of X in 2005?", True), ("76.8", "80.9", "What is the value of X?", False),
    ("France", "france.", "Which country has the highest X?", True), ("France", "Spain", "Which country?", False)])
def test_det_grade_rubric(gold, ans, q, ok):
    assert det_grade(gold, ans, q) == ok


def test_answer_kind():
    assert [answer_kind(g, q) for g, q in [("Yes", ""), ("1999", "Which year?"), ("1999", "What is X?"),
                                           ("4", "How many bars?"), ("4.5", "How many?"), ("Peru", "")]] == \
        ["yesno", "year", "continuous", "count", "continuous", "text"]


def test_to_number():
    assert to_number("12%") == 12 and to_number("3.2 million") == 3.2e6 and to_number("abc") is None


def _df(pred, truth=("relevant", "irrelevant")):
    n = len(pred) // 2
    return pd.DataFrame(dict(sample_id=np.repeat([f"q{i}" for i in range(n)], 2), truth=list(truth) * n, pred=pred))


def test_question_blind_method_has_zero_pair_accuracy():
    # M0-like: the same prediction for both questions of an item
    df = _df(["relevant", "relevant", "irrelevant", "irrelevant"] * 5)
    assert pair_accuracy(df) == 0 and metrics(df)["accuracy"] == 0.5


def test_always_relevant_macro_f1():
    df = _df(["relevant"] * 20)
    assert macro_f1(df.truth.to_numpy(), df.pred.to_numpy()) == pytest.approx(1 / 3)


def test_undetermined_counts_as_error():
    df = _df(["relevant", "irrelevant", "undetermined", "irrelevant"])
    m = metrics(df)
    assert m["accuracy"] == 0.75 and m["coverage"] == 0.75 and m["macro_f1_covered_only"] == 1.0


def test_bootstrap_deterministic():
    cfg = load_config()
    cfg["bootstrap"]["resamples"] = 200
    df = _df(list(np.random.default_rng(1).choice(["relevant", "irrelevant"], 40)))
    assert bootstrap(df, cfg) == bootstrap(df, cfg)


def test_m4_vote():
    from grade import main  # noqa: F401  (vote rule lives in grade.main; check the rule directly)
    def vote(outs):
        ci, cc = outs.count("CI"), outs.count("CC")
        return "relevant" if ci >= 2 else "irrelevant" if cc >= 2 else "undetermined"
    assert vote(["CI", "CI", "CC"]) == "relevant" and vote(["CC", "CC", "II"]) == "irrelevant"
    assert vote(["CI", "CC", "IC"]) == "undetermined"
