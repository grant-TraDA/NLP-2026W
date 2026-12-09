import pandas as pd

from annotation_results import load
from src.annotation.documents import read_docx, read_txt, write_docx, write_txt

BATCH = pd.DataFrame({"item_id": ["i00001", "i00002", "i00003"],
                      "headline": ["Wojna!", "Nowy rząd | portal", "Co dalej?"]})


def test_docx_round_trip(tmp_path):
    from docx import Document
    path = tmp_path / "paczka_001.docx"
    write_docx(path, 1, BATCH)
    doc = Document(path)
    doc.tables[0].cell(0, 1).text = "TAK"                 # consent
    doc.tables[1].cell(1, 2).text = "TAK"
    doc.tables[1].cell(2, 2).text = "nie"
    doc.tables[1].cell(3, 3).text = "1"
    doc.save(path)
    df, consent = read_docx(path)
    assert consent == "TAK"
    assert list(df.item_id) == ["i00001", "i00002", "i00003"]
    assert list(df.headline) == list(BATCH.headline)
    assert list(df.clickbait) == ["TAK", "nie", None] and list(df.nieczytelne) == [None, None, "1"]


def test_txt_round_trip(tmp_path):
    path = tmp_path / "paczka_002.txt"
    write_txt(path, 2, BATCH)
    lines = path.read_text(encoding="utf-8").split("\n")
    answers = iter(["clickbait: TAK", "clickbait:NIE", "clickbait: "])
    for i, line in enumerate(lines):
        if line.startswith("ZGODA"):
            lines[i] = line + "TAK"
        elif line.startswith("clickbait:"):          # only the answer lines, not the guide
            lines[i] = next(answers)
    path.write_text("\n".join(lines), encoding="utf-8")
    df, consent = read_txt(path)
    assert consent == "TAK"
    assert list(df.headline) == list(BATCH.headline)     # a '|' in a headline is safe
    assert list(df.clickbait) == ["TAK", "NIE", None]


def test_txt_reads_team_ids(tmp_path):
    path = tmp_path / "paczka_zespol_ania.txt"
    write_txt(path, 1, pd.DataFrame({"item_id": ["t001", "t002"], "headline": ["Co dalej?", "Wojna"]}))
    df, _ = read_txt(path)
    assert list(df.item_id) == ["t001", "t002"]


def test_txt_consent_typed_in_brackets(tmp_path):
    path = tmp_path / "paczka_002.txt"
    write_txt(path, 2, BATCH)
    path.write_text(path.read_text(encoding="utf-8").replace("TAK/NIE): ", "TAK): "), encoding="utf-8")
    assert read_txt(path)[1] == "TAK"


def test_load_drops_empty_copies(tmp_path):
    write_txt(tmp_path / "paczka_001.txt", 1, BATCH)     # empty copy
    path = tmp_path / "paczka_001.docx"
    write_docx(path, 1, BATCH)
    from docx import Document
    doc = Document(path)
    for i in range(1, 4):
        doc.tables[1].cell(i, 2).text = "NIE"
    doc.save(path)
    write_txt(tmp_path / "paczka_002.txt", 2, BATCH)
    long, files = load(tmp_path)
    assert set(long.annotator) == {"b001a"}
    assert len(long) == 3 and set(long.clickbait) == {0}
    assert sorted(files.status) == ["kept", "less than half filled", "less than half filled"]


def test_load_same_batch_several_people(tmp_path):
    from docx import Document

    def filled(name, answers):
        path = tmp_path / name
        write_docx(path, 1, BATCH)
        doc = Document(path)
        for i, a in enumerate(answers, 1):
            doc.tables[1].cell(i, 2).text = a
        doc.save(path)

    filled("paczka_001.docx", ["TAK", "NIE", "NIE"])
    filled("paczka_001_Jan_Kowalski.docx", ["NIE", "NIE", "NIE"])   # another person
    filled("paczka_001_kopia.docx", ["TAK", "NIE", "NIE"])          # the first one sent twice
    long, files = load(tmp_path)
    assert sorted(long.annotator.unique()) == ["b001a", "b001b"]
    assert set(long.batch) == {1}
    assert files.status.str.startswith("duplicate").sum() == 1
