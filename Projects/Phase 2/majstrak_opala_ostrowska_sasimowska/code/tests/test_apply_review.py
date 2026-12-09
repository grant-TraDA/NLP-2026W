
import pandas as pd

import apply_review


def test_choice_picks_version(tmp_path, monkeypatch):
    (tmp_path / "data/interim").mkdir(parents=True)
    cand = pd.DataFrame({"text": ["a", "b", "c", "d"], "keep": ["", "", "", ""]})
    cand.to_csv(tmp_path / "data/interim/x.csv", index=False)
    sheet = pd.DataFrame({"cand_file": ["x.csv"] * 4, "cand_row": ["0", "1", "2", "3"],
                          "A": ["a", "b", "c", "d"], "B": ["", "b longer", "", ""], "C": ["", "", "", ""],
                          "choice": ["a", "B", "NO", ""], "corrected_text": ["", "", "", "fixed d"]})
    sheet.to_excel(tmp_path / "r.xlsx", sheet_name="1918-39", index=False)
    monkeypatch.setattr(apply_review, "ROOT", tmp_path)
    apply_review.apply(apply_review.decisions(tmp_path / "r.xlsx"))
    out = pd.read_csv(tmp_path / "data/interim/x.csv", dtype=str)
    assert out["text"].tolist() == ["a", "b longer", "c", "fixed d"]
    assert out["keep"].tolist() == ["1", "1", "0", "1"]
