from src.ocr.postcorrect import correct


def test_fixes_typical_ocr_errors():
    assert correct("Na Górnym Slasku Redukcje")[0] == "Na Górnym Śląsku Redukcje"
    assert correct("WALKA 0 PŁACE W GÓRNICTWIE")[0] == "WALKA O PŁACE W GÓRNICTWIE"
    assert correct("Marszalek w Berlinie")[0] == "Marszałek w Berlinie"


def test_keeps_old_spelling_and_names():
    for text in ("Kurjer o Bolszewji", "historja", "KONFERENCJA SKOŃCZY SIĘ NA NICZEM",
                 "Admirał Spee", "Hilary Minc", "Pierwsza fara bitwy"):
        assert correct(text) == (text, [])
