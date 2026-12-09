from src.harvest.wayback import headline_candidates

HTML = """<html><head><script>var x = "Nie ten tekst w skrypcie";</script></head><body>
<nav><a href="/">Strona główna portalu informacyjnego</a></nav>
<div class="top-news"><h2><a href="/1">Piąta noc papieża w szpitalu przebiegła spokojnie</a></h2></div>
<div class="list"><a href="/2">Od dziś wyższa stawka VAT na Internet</a>
<a href="/3">Więcej wiadomości z kraju i ze świata</a>
<a href="/4">Pogoda</a><a href="/5">12:30 3:1 2005</a>
<a href="/6">Od dziś wyższa stawka VAT na Internet</a></div>
<footer><a href="/7">Regulamin serwisu i polityka prywatności</a></footer>
</body></html>"""


def test_web_candidates_rank_headings_and_drop_noise():
    got = [c["text"] for c in headline_candidates(HTML)]
    assert got == ["Piąta noc papieża w szpitalu przebiegła spokojnie",
                   "Od dziś wyższa stawka VAT na Internet"]
