import pytest

from src.ocr.cer import cer


def test_cer():
    assert cer("Nowy rząd", "Nowy rząd") == 0
    assert cer("abcd", "abce") == pytest.approx(0.25)
