import pandas as pd

from src.headlines.clean import clean, dedup_key, needs_review, normalize


def test_normalize_quotes_dashes_spaces():
    assert normalize("„Wojna”  —  koniec") == '"Wojna" - koniec'


def test_dedup_key_ignores_case_and_punctuation():
    assert dedup_key("Wojna!") == dedup_key("WOJNA")


def test_clean_drops_duplicates_and_bad_lengths():
    df = pd.DataFrame({"text": ["Wojna!", "WOJNA", "ab", "x" * 300, "Nowy rząd"]})
    out = clean(df)
    assert list(out["text"]) == ["Wojna!", "Nowy rząd"]


def test_needs_review_flags_crime_and_names():
    assert needs_review("Zabójstwo na Pradze")
    assert needs_review("Proces przeciw Janowi Kowalskiemu")
    assert not needs_review("Sejm uchwalił budżet")
