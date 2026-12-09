"""Links to news articles on home pages, and the titles of those articles."""
import re
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, UnicodeDammit

SLUG = re.compile(r"[a-z0-9ąćęłńóśźż]+(-[a-z0-9ąćęłńóśźż]+){3,}", re.IGNORECASE)
ARTICLE_ID = re.compile(r"\d{5,}|\d+,\d+,\d+")
NOT_ARTICLE = re.compile(r"/(tag|tagi|autor|autorzy|kategoria|temat|tematy|szukaj|program-tv|"
                         r"horoskop|pogoda|kalkulator|sklep|promocj|partner|sponsor|reklama|"
                         r"regulamin|polityka-prywatnosci|newsletter|prenumerata|subskrypcja|"
                         r"login|konto|poczta|redir|mapa)\b|/0,\d+\.html|utm_|"
                         r"[?&](ad|adv|campaign|banner)=", re.IGNORECASE)
WAYBACK = re.compile(r"^https?://web\.archive\.org/web/\d+[a-z_]*/", re.IGNORECASE)
# Portal names appended to page titles: "Tytuł - Wiadomości", "Tytuł | Onet".
TITLE_SUFFIX = re.compile(r"\s*(\||–|—|-|::|»)\s*[^|–—:»]{2,40}$")


def registrable(host: str) -> str:
    """'wiadomosci.onet.pl' -> 'onet.pl' (enough for Polish portals)."""
    parts = (host or "").lower().split(":")[0].split(".")
    return ".".join(parts[-2:])


def original_url(url: str) -> str:
    return WAYBACK.sub("", url or "")


def is_article_url(url: str, site: str) -> bool:
    url = original_url(url)
    p = urlparse(url)
    if p.scheme not in ("http", "https") or registrable(p.netloc) != registrable(urlparse(
            site if "//" in site else f"http://{site}").netloc):
        return False
    if NOT_ARTICLE.search(url):
        return False
    path = p.path.rstrip("/")
    return bool(SLUG.search(path) or ARTICLE_ID.search(path + ("?" + p.query if p.query else "")))


def absolute(href: str, base: str) -> str:
    return original_url(urljoin(base, href or ""))


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def page_titles(html: bytes | str) -> dict[str, str]:
    """{'og_title', 'title', 'h1'} of an article page ('' when missing)."""
    if isinstance(html, bytes):
        html = UnicodeDammit(html, ["utf-8", "iso-8859-2", "windows-1250"]).unicode_markup
    soup = BeautifulSoup(html, "html.parser")
    og = soup.find("meta", attrs={"property": "og:title"}) or soup.find("meta", attrs={"name": "og:title"})
    h1 = soup.find("h1")
    title = _clean(soup.title.get_text(" ")) if soup.title else ""
    return {"og_title": _drop_domain(_clean(og.get("content", ""))) if og else "",
            "title": strip_suffix(title),
            "h1": _clean(h1.get_text(" ")) if h1 else ""}


def _drop_domain(title: str) -> str:
    """'Kolejna rozprawa w październiku - PolsatNews.pl' -> 'Kolejna rozprawa w październiku'."""
    return re.sub(r"\s+[-|–]\s+[\w .]*\.(pl|com|eu)$", "", title, flags=re.IGNORECASE)


def strip_suffix(title: str) -> str:
    """'Tytuł artykułu - Wiadomości | Onet' -> 'Tytuł artykułu'."""
    prev = None
    while prev != title:
        prev = title
        m = TITLE_SUFFIX.search(title)
        if m and len(title[:m.start()].split()) >= 3:
            title = title[:m.start()]
    return title.strip()
