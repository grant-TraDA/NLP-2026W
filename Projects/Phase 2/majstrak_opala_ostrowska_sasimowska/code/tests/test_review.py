
from make_review_sheet import reasons


def test_cut_headlines_are_flagged():
    assert "cut?" in reasons("Walka między obozem rządowym a", 1.0, False)
    assert "cut?" in reasons("Nowe przepi-", 1.0, False)
    assert "cut?" not in reasons("Spotkanie w Kraków", 1.0, False)
    assert reasons("Dalsze aresztowania na Śląsku", 1.0, False) == ""

from PIL import Image

from make_review_sheet import crop
from src.harvest.alto import Block, Line
from src.headlines.variants import best_match, lines_in, page_detections, scan_versions, split_title


def _lines():
    body = [Line(9, f"tekst artykułu numer {i}", 10, 0, 300 + 12 * i, 400) for i in range(30)]
    return [Line(1, "Chłopi nie powinni", 40, 0, 100, 300), Line(1, "bać się", 22, 0, 145, 120),
            Line(1, "nowych metod", 40, 0, 172, 250),
            Line(1, "uprawowych i hodowlanych", 20, 0, 217, 260)] + body


def test_versions_and_title_split():
    lines = _lines()
    full = Block("Chłopi nie powinni nowych metod uprawowych i hodowlanych", 40, 0, 100, 300, 140)
    title, sub = split_title(lines_in(full, lines))
    # lowercase lines continue the sentence, so they stay in the title
    assert (title, sub) == ("Chłopi nie powinni bać się nowych metod uprawowych i hodowlanych", "")
    v = scan_versions(full, "Chłopi nie powinni nowych metod", full.text, lines, page_detections(lines))
    assert v["B"] == full.text
    assert v["C"] == "Chłopi nie powinni bać się nowych metod uprawowych i hodowlanych"


def test_split_keeps_unfinished_title():
    big, small = 100, 60
    lines = [Line(1, "Tramwaj runął do", big, 0, 0, 300), Line(1, "53 ludzi zginęło", small, 0, 110, 200),
             Line(2, "Mussolini zdrowy", big, 0, 300, 300), Line(2, "Przekonali się o tym dziennikarze", small, 0, 410, 300)]
    assert split_title(lines[:2]) == ("Tramwaj runął do 53 ludzi zginęło", "")
    assert split_title(lines[2:]) == ("Mussolini zdrowy", "Przekonali się o tym dziennikarze")


def test_line_above_and_raw_title():
    lines = [Line(1, "Wybuch benzyny", 50, 0, 0, 300), Line(2, "Uśmiercił 12 osób", 80, 0, 60, 300)] +         [Line(9, f"tekst {i}", 10, 0, 300 + 12 * i, 300) for i in range(30)]
    box = Block("Uśmiercił 12 osób", 80, 0, 60, 300, 80)
    v = scan_versions(box, "Uśmiercił 12 osób", box.text, lines, page_detections(lines))
    assert "Wybuch benzyny Uśmiercił 12 osób" in v.values()  # in C or E, shown once
    assert v["H"] == ""  # no OCR correction, so the raw title equals A
    v = scan_versions(box, "Uśmiercił 12 osób!", box.text, lines, page_detections(lines))
    assert "Uśmiercił 12 osób" in v.values()  # the raw title is offered (as B or H)


def test_best_match_needs_overlap():
    far = Block("x", 1, 1000, 1000, 10, 10)
    assert best_match(Block("a", 1, 0, 0, 10, 10), [far]) is None


def test_crop_marks_box(tmp_path):
    img = Image.new("RGB", (1000, 1000), "white")
    crop(img, (400, 400, 200, 50), tmp_path / "c.jpg")
    out = Image.open(tmp_path / "c.jpg")
    assert out.width <= 500 and out.height <= 360
    assert out.getpixel((out.width // 2, int(out.height * 0.3)))[1] > 200  # background stays white
