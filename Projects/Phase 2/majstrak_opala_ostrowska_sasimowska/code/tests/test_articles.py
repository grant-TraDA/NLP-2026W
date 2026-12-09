from src.harvest.articles import is_article_url, page_titles, strip_suffix
from src.harvest.gdelt import clean_link_text


def test_article_urls():
    assert is_article_url("https://wiadomosci.onet.pl/kraj/wielki-pozar-w-stolicy/abc123", "https://www.onet.pl/")
    assert is_article_url("http://wiadomosci.gazeta.pl/Wiadomosci/1,80269,4595058.html", "http://www.gazeta.pl/")
    assert not is_article_url("https://www.onet.pl/pogoda", "https://www.onet.pl/")
    assert not is_article_url("https://www.brother.pl/stac-cie-na-wiecej-drukarek", "https://www.wp.pl/")
    assert not is_article_url("https://next.gazeta.pl/next/0,0.html#s=BoxBizNav", "http://www.gazeta.pl/")
    assert not is_article_url("http://www.onet.pl/redir/redir.rd?banner=3ca6845", "http://www.onet.pl/")


def test_titles():
    html = ('<html><head><title>Putin grozi Zachodowi - Wiadomości | Onet</title>'
            '<meta property="og:title" content="Putin grozi Zachodowi"></head><h1>Putin grozi</h1></html>')
    assert page_titles(html) == {"og_title": "Putin grozi Zachodowi", "title": "Putin grozi Zachodowi",
                                 "h1": "Putin grozi"}
    assert strip_suffix("Krótki - Onet") == "Krótki - Onet"  # too short to cut


def test_link_text_furniture():
    assert clean_link_text("Polityka Polska NEWSWEEK 17 godzin temu PiS zaczyna pisać program") == \
        "PiS zaczyna pisać program"
    assert clean_link_text("Kamil Stoch po wizycie w szpitalu 145 540") == "Kamil Stoch po wizycie w szpitalu"


def test_glued_author_and_domain():
    assert clean_link_text("Żaneta GotowalskaZaczynał w kryminale") == "Zaczynał w kryminale"
    assert clean_link_text("Mariusz Max-Kolonko wchodzi do polityki") == "Mariusz Max-Kolonko wchodzi do polityki"
    assert clean_link_text("Kolejna rozprawa w październiku - PolsatNews.pl") == "Kolejna rozprawa w październiku"
