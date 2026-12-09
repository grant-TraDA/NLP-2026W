from src.harvest.alto import headline_candidates, page_size, parse_blocks, scale_block


ALTO = """<?xml version="1.0" encoding="utf-8"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v3#"><Layout><Page><PrintSpace>
 <TextBlock ID="b1" HPOS="0" VPOS="100" WIDTH="900" HEIGHT="80">
  <TextLine HEIGHT="80"><String CONTENT="Wielka"/><SP/><String CONTENT="wy"/><HYP CONTENT="-"/></TextLine>
  <TextLine HEIGHT="78"><String CONTENT="grana!"/></TextLine>
 </TextBlock>
 <TextBlock ID="b2" HPOS="0" VPOS="300" WIDTH="400" HEIGHT="200">
  <TextLine HEIGHT="20"><String CONTENT="Zwykły"/><SP/><String CONTENT="tekst"/></TextLine>
 </TextBlock>
 <TextBlock ID="b3" HPOS="0" VPOS="600" WIDTH="400" HEIGHT="200">
  <TextLine HEIGHT="21"><String CONTENT="Dalszy"/><SP/><String CONTENT="tekst"/></TextLine>
 </TextBlock>
</PrintSpace></Page></Layout></alto>"""


def test_alto_joins_hyphenation_and_picks_large_type():
    blocks = parse_blocks(ALTO.encode("utf-8"))
    assert blocks[0].text == "Wielka wygrana!"
    cands = headline_candidates(blocks)
    assert [b.text for b in cands] == ["Wielka wygrana!"]


STYLED = """<?xml version="1.0" encoding="utf-8"?>
<alto><Styles><TextStyle ID="f1" FONTSIZE="8"/><TextStyle ID="f2" FONTSIZE="30"/></Styles>
<Layout><Page WIDTH="1000" HEIGHT="2000"><PrintSpace>
 <TextBlock ID="a" STYLEREFS="f2 par1" HPOS="0" VPOS="0" WIDTH="10" HEIGHT="10">
  <TextLine HEIGHT="5"><String CONTENT="Duży"/></TextLine></TextBlock>
 <TextBlock ID="b" STYLEREFS="f1" HPOS="0" VPOS="50" WIDTH="10" HEIGHT="10">
  <TextLine HEIGHT="50"><String CONTENT="mały"/></TextLine></TextBlock>
</PrintSpace></Page></Layout></alto>"""


def test_style_refs_with_several_ids_and_size_modes():
    xml = STYLED.encode("utf-8")
    by_style = {b.text: b.size for b in parse_blocks(xml)}
    assert by_style == {"Duży": 30, "mały": 8}
    by_height = {b.text: b.size for b in parse_blocks(xml, size_from="height")}
    assert by_height == {"Duży": 5, "mały": 50}


def test_missing_style_switches_whole_page_to_heights():
    xml = STYLED.replace(' STYLEREFS="f1"', "").encode("utf-8")
    sizes = {b.text: b.size for b in parse_blocks(xml)}
    assert sizes == {"Duży": 5, "mały": 50}  # never points mixed with pixels


def test_page_size_and_scaling():
    xml = STYLED.encode("utf-8")
    assert page_size(xml) == (1000, 2000)
    b = scale_block(parse_blocks(xml)[1], 0.5, 2)
    assert (b.hpos, b.vpos, b.width, b.height) == (0, 100, 5, 20)


BOILER = ["Warszawa, sobota 7 — niedziela 8 grudnia 1940 r.", "Dziś 18 stron", "Cena 20 gr",
          "Nr 288", "N", "Rok XVII", "Wydanie poranne", "10 gr.", "Sobota, 7 grudnia 1940"]
HEADLINES = ["Zwykłe raidy bombowe na Londyn", "Znów S.O.S.", "Nowy rząd", "Rozbity konwój",
             "Warszawa przygotowuje się do zimy", "Sobotnie zebranie Sejmu",
             "Cenne znalezisko w Gnieźnie"]


def test_boilerplate_filter():
    from src.harvest.alto import is_boilerplate
    assert all(is_boilerplate(t) for t in BOILER)
    assert not any(is_boilerplate(t) for t in HEADLINES)


def _line(block, text, height, vpos, hyphen=False):
    from src.harvest.alto import Line
    return Line(block, text, height, 0, vpos, 100, hyphen)


def test_line_level_finds_headline_inside_article_block():
    from src.harvest.alto import line_headline_candidates
    body = [_line(0, f"tekst {i}", 10, 100 + 12 * i) for i in range(20)]
    lines = ([_line(0, "Rozbity", 30, 0, hyphen=True), _line(0, "konwój", 30, 32),
              _line(0, "przez działa dalekonośne", 14, 64)] + body
             + [_line(1, "Dziś 18 stron", 30, 900)])
    got = line_headline_candidates(lines)
    assert [b.text for b in got] == ["Rozbitykonwój przez działa dalekonośne"]
    only_tall = line_headline_candidates(lines, continue_ratio=None)
    assert [b.text for b in only_tall] == ["Rozbitykonwój"]


def test_line_level_cuts_run_on_text():
    from src.harvest.alto import line_headline_candidates
    lines = [_line(0, "Wielki tytuł", 30, 0)] + [_line(0, "x" * 80, 14, 40 + i) for i in range(5)] \
        + [_line(1, "tekst", 10, 200 + i) for i in range(30)]
    got = line_headline_candidates(lines, max_chars=200)
    assert len(got) == 1 and got[0].text.startswith("Wielki tytuł") and len(got[0].text) <= 200


def test_merge_adjacent_joins_stacked_lines_only():
    from src.harvest.alto import Block, merge_adjacent
    title = Block("Hutnicy zwiększą wysiłki", 50, 100, 100, 600, 50)
    second = Block("w budowie silnej Polski", 50, 120, 160, 560, 50)
    far = Block("Inny nagłówek", 50, 100, 600, 400, 50)
    beside = Block("Obok w kolumnie", 48, 900, 100, 300, 48)
    tiny = Block("tekst", 12, 100, 215, 600, 12)
    got = [b.text for b in merge_adjacent([title, second, far, beside, tiny])]
    assert "Hutnicy zwiększą wysiłki w budowie silnej Polski" in got
    assert {"Inny nagłówek", "Obok w kolumnie", "tekst"} <= set(got)
    assert len(got) == 4
