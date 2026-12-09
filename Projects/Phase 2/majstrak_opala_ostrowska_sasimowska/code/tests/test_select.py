
from select_headlines import auto_ok


def test_auto_ok_accepts_clean_headlines():
    assert auto_ok("Powers odpowiada przed trybunałem ZSRR", 1.0)
    assert auto_ok("Walka z lichwą mięsną", 1.0)
    assert auto_ok("Rozbity konwój", 1.0)


def test_auto_ok_rejects_noise():
    assert not auto_ok("czat Poznaniu rozpo", 1.0)            # fragment, lower case
    assert not auto_ok("Erwawa tragedia mffiossia", 0.6)      # low confidence
    assert not auto_ok("Robotnik", 1.0)                       # too short / masthead
    assert not auto_ok("GŁOS WIELKOPOLSKI", 1.0)              # masthead
    assert not auto_ok("Dziś 18 stron", 1.0)                  # page furniture
    assert not auto_ok("tłumaczyć obawą przed utratą", 1.0)   # body text
    assert not auto_ok("Zabójstwo Jana Kowalskiego w Radomiu", 1.0)  # private person + crime


def test_auto_ok_rejects_odd_ocr_characters():
    assert not auto_ok("Mjr. Makowski ^ kanałem Panamskim", 1.0)
    assert not auto_ok("Panorama bitwy w Olszynce Grochowskie] sianie", 1.0)


def test_auto_ok_rejects_slogans_imprint_and_body_text():
    for t in ("NIECH ŻYJE SOCJALIZM!", "MIECH ŻYJE SOCJALIZM!", "Popierajcie wyroby krajowe",
              "Towarzysze i Towarzyszki! Reakcyjna większość sejmowa", "Od Wydawnictwa",
              "Redakcja i Administracja: Warecka 7", "Polska Partia Socjalistyczna",
              "Guenther Weil. (PAP) .. Trwają finałowe koncerty", "Wojciech Niemirycz",
              "Banki, ubezpieczenia", "WIECZÓR! 10"):
        assert not auto_ok(t, 1.0), t
    assert auto_ok("Marsz na Berlin udaremniony przez policję pruską", 1.0)


def test_tidy_strips_page_refs_and_uses_title():
    from select_headlines import tidy
    assert tidy({"text": "Sir. 3: OBŁUDNA GRA NIEMIEC", "extraction": "alto"})[0] == "OBŁUDNA GRA NIEMIEC"
    assert tidy({"text": "Mussolini zdrowy Przekonali się o tym", "main_title": "Mussolini zdrowy",
                 "extraction": "alto"})[0] == "Mussolini zdrowy"
    assert tidy({"text": "Na Górnym Slasku", "extraction": "pdf"}) == ("Na Górnym Śląsku", "Slasku→Śląsku")
