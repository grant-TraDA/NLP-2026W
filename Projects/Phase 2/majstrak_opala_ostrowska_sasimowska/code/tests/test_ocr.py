import pytest

from src.ocr.cer import bootstrap_ci, cer, wer
from src.ocr.engines import alto_text_in_box

ALTO = """<?xml version="1.0" encoding="utf-8"?>
<alto><Layout><Page WIDTH="1000" HEIGHT="1000"><PrintSpace><TextBlock>
 <TextLine VPOS="100" HPOS="100"><String CONTENT="Wielka" HPOS="100" VPOS="100" WIDTH="200" HEIGHT="50"/>
  <String CONTENT="wy" HPOS="320" VPOS="100" WIDTH="80" HEIGHT="50"/><HYP CONTENT="-"/></TextLine>
 <TextLine VPOS="160" HPOS="100"><String CONTENT="grana!" HPOS="100" VPOS="160" WIDTH="200" HEIGHT="50"/></TextLine>
 <TextLine VPOS="600" HPOS="100"><String CONTENT="tekst" HPOS="100" VPOS="600" WIDTH="100" HEIGHT="20"/></TextLine>
</TextBlock></PrintSpace></Page></Layout></alto>""".encode("utf-8")


def test_alto_text_in_box_scales_and_joins_hyphen():
    # image is half the ALTO size: box in image pixels
    assert alto_text_in_box(ALTO, (40, 40, 200, 80), 500, 500) == "Wielka wygrana!"
    assert alto_text_in_box(ALTO, (0, 280, 500, 50), 500, 500) == "tekst"
    assert alto_text_in_box(ALTO, (400, 400, 50, 50), 500, 500) == ""


def test_wer_and_cer():
    assert wer("Nowy rząd powołany", "Nowy rzad powołany") == pytest.approx(1 / 3)
    assert cer("Nowy rząd", "Nowy rzad") == pytest.approx(1 / 9)


def test_bootstrap_ci_contains_point_and_handles_empty():
    pairs = [("abcd", "abce"), ("Nowy rząd", "Nowy rząd"), ("Wojna", "Wajna")] * 5
    for metric in ("cer", "wer"):
        v, lo, hi = bootstrap_ci(pairs, n_boot=200, metric=metric)
        assert lo <= v <= hi
    assert all(x != x for x in bootstrap_ci([]))  # NaN
