from src.harvest.gdelt import fix_mojibake, headlines_by_site, is_headline


def test_fix_mojibake_latin2():
    assert fix_mojibake("Kalkulator zakupów na firmê") == "Kalkulator zakupów na firmę"
    assert fix_mojibake("Sk³adki ZUS dla dzia³alno¶ci") == "Składki ZUS dla działalności"
    assert fix_mojibake("Zwykły tekst bez błędów") == "Zwykły tekst bez błędów"


def test_headline_filter_and_order():
    assert is_headline("Czarny dzień Rosjan. Stracili pięć cennych jednostek")
    assert not is_headline("Program TV na dziś wieczór")
    assert not is_headline("Na dobre")  # too short
    links = [("s", 9, "Drugi nagłówek na stronie głównej"), ("s", 2, "Pierwszy nagłówek na stronie głównej"),
             ("s", 5, "Pogoda na weekend w całej Polsce"), ("s", 11, "Pierwszy nagłówek na stronie głównej")]
    assert headlines_by_site(links)["s"] == [(2, "Pierwszy nagłówek na stronie głównej"),
                                             (9, "Drugi nagłówek na stronie głównej")]


def test_clean_link_text():
    from src.harvest.gdelt import clean_link_text
    assert clean_link_text("Kolejni polscy żołnierze ranni na granicy00:39") == "Kolejni polscy żołnierze ranni na granicy"
    assert clean_link_text("16 Kiedy ostatnie pożegnanie?") == "Kiedy ostatnie pożegnanie?"
    assert clean_link_text("500 plus dla rodzin") == "500 plus dla rodzin"  # lowercase after number: kept


def test_clean_link_text_dates_and_times():
    from src.harvest.gdelt import clean_link_text
    assert clean_link_text("11/21/2022Michniewicz: Skład na Meksyk?") == "Michniewicz: Skład na Meksyk?"
    assert clean_link_text("13:10 Ojciec Dudy mówi, co myśli") == "Ojciec Dudy mówi, co myśli"


def test_sponsored_and_glued_labels():
    from src.harvest.gdelt import clean_link_text
    assert not is_headline("Rola Polski w procesie odbudowy Ukrainy Materiał sponsorowany")
    assert clean_link_text("Tak szybko rosły ceny. GUS podał daneTVN24 Biznes") == "Tak szybko rosły ceny. GUS podał dane"
    assert clean_link_text("WideoZablokowali uciekającego kierowcę") == "Zablokowali uciekającego kierowcę"
