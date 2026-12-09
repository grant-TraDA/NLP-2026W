import pytest

from src.headlines.normalize import candidates, evaluate, normalize_text
from src.ocr.confidence import text_confidence


@pytest.mark.parametrize("old,new", [
    ("KURJER WARSZAWSKI", "KURIER WARSZAWSKI"),
    ("Djabeł w historji Rosyi", "Diabeł w historii Rosji"),
    ("Komisya sejmowa", "Komisja sejmowa"),
    ("Z pod Warszawy", "Spod Warszawy"),
    ("Materjały z nad morza", "Materiały znad morza"),
    ("Belgja i Francja", "Belgia i Francja"),
])
def test_old_spelling_is_modernized(old, new):
    assert normalize_text(old) == new


@pytest.mark.parametrize("text", [
    "Objął urząd", "Linia kolejowa i odjazd pociągu", "Marszałek Badoglio ustąpił",
    "Zwykłe raidy bombowe na Londyn", "Nowy rząd, 12 ministrów!",
])
def test_modern_text_and_names_unchanged(text):
    assert normalize_text(text) == text


def test_candidates_only_known_patterns():
    assert "historia" in candidates("historja")
    assert candidates("dom") == set()


def test_evaluate_metrics():
    r = evaluate([("Kurjer", "Kurier"), ("Nowy rząd", "Nowy rząd")])
    assert r["cer_before"] > 0 and r["cer_after"] == 0 and r["rer"] == 1
    assert r["change_error_ratio"] == 1


def test_confidence_flags_garbage_not_names():
    assert text_confidence("Marszałek Badoglio ustąpił") >= 0.75
    assert text_confidence("Walka z lichwą mięsną") >= 0.75
    assert text_confidence("liEGi ŻIJ") < 0.75
    assert text_confidence("Mniegmw. oset norodoife") < 0.75
