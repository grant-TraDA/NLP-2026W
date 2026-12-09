# Annotation guide: is the headline clickbait?

*Version 1.1 (18.11.2026). NLP project, topic 1: Polish press headlines 1918–today. English translation of `instrukcja.pdf`.*

## The task in short
You get a batch of **100 headlines** from Polish newspapers and news websites, 1918–2025. For **every** headline, choose **TAK** (yes) or **NIE** (no) in the `clickbait` column. **No justification is needed.** Do not leave empty fields (exception: unreadable headlines, see below). It takes no more than an hour (less than a minute per headline).

The batch comes in three formats with the same content; pick one and return only that file:

- `paczka_XXX.xlsx` (Excel): TAK/NIE drop-down lists, fewest mistakes,
- `paczka_XXX.docx` (Word): a table; type TAK/NIE in the clickbait column,
- `paczka_XXX.txt` (Notepad): after each headline, type the answer after the colon, e.g. `clickbait: TAK`.

Fields:

| column | what to enter |
|---|---|
| `id` | nothing (headline number) |
| `naglowek` | nothing (headline text) |
| `clickbait` | **TAK** or **NIE** (in Excel, from the drop-down list) |
| `nieczytelne` | **1** if the text is so garbled that it cannot be judged; otherwise empty |

We hide the newspaper and the year so as not to suggest an answer. Some headlines come from OCR of old scans and may contain typos.

**Non-Polish speakers:** translate the headlines yourself (e.g. DeepL or Google Translate), but write the labels in Polish as above: TAK or NIE, and 1 in `nieczytelne`. Add `_EN` at the end of the file name (see "Order of work").

## What counts as clickbait here
**A lure headline raises curiosity or emotion at the expense of information:** instead of saying what happened, it pushes you to read on. We do not judge:
- whether the headline is **true**,
- whether the topic is **serious** or sensational (a bloody crime reported plainly is not a device),
- **period style** (old spelling such as "Kurjer" or "djabeł" is not a device),
- political views or propaganda as such. A propaganda headline is clickbait only if it uses one of the devices below.

## When to answer TAK: four typical devices
**One** device is enough for TAK. You do not record which one; the list only helps you decide. Examples are Polish headlines with an English gloss.

### 1. forward-reference
The headline points to something it does not name, e.g. with "to" (this), "ten" (this one), "tak" (like this), "oto" (here is), "dlaczego" (why), "jak" (how), "kto" (who), "co" (what), or with a colon or ellipsis announcing more. Only someone who reads the article learns the information.
- TAK: „Oto co zrobił minister po powrocie z Paryża” (Here is what the minister did after returning from Paris)
- TAK: „To odkrycie zmieni medycynę” (This discovery will change medicine)
- TAK: „Dlaczego ceny chleba rosną? Odpowiedź zaskakuje” (Why are bread prices rising? The answer is surprising)
- NIE: „Minister wrócił z Paryża; rozmowy o kredycie zakończone” (The minister returned from Paris; loan talks concluded): we know what happened
- NIE: „Dlaczego Sejm odrzucił ustawę: brak większości” (Why the Sejm rejected the bill: no majority): the question is answered at once

### 2. curiosity gap
The headline deliberately withholds the key fact (who, what, how much, the outcome) or stresses mystery or surprise ("nieoczekiwany" unexpected, "sekret" secret, "nikt się nie spodziewał" nobody expected, "wiemy, kto…" we know who…).
- TAK: „Tajemnicza wizyta w Belwederze” (A mysterious visit at the Belweder palace)
- TAK: „Nikt się tego nie spodziewał. Niezwykły finał procesu” (Nobody expected this. An unusual end to the trial)
- TAK: „Znany aktor zdradza swój sekret” (A famous actor reveals his secret)
- NIE: „Wizyta ambasadora Francji w Belwederze” (The French ambassador visits the Belweder): we know who and where
- NIE: „Proces zakończony wyrokiem uniewinniającym” (Trial ends in acquittal)

*Note:* forward-reference and curiosity gap often occur together; that is still one TAK.

### 3. direct address
The headline speaks to the reader: "ty"/"wy" (you), "Pan/Pani" (formal you), the imperative, a question addressed to the reader.
- TAK: „Sprawdź, czy twoje oszczędności są bezpieczne” (Check whether your savings are safe)
- TAK: „Obywatele! Wszyscy do urn” (Citizens! Everyone to the polls)
- TAK: „Czy wiesz, co jesz?” (Do you know what you eat?)
- NIE: „Rząd apeluje o udział w wyborach” (The government calls for turnout in the election): a report of an appeal, not an address to the reader
- NIE: „Czy Polska przystąpi do paktu?” (Will Poland join the pact?): a question not addressed to the reader; it may be another device

### 4. emotional wording
Strongly evaluative or emotive words beyond what the news needs: "szok" (shock), "dramat" (drama), "skandal" (scandal), "horror", "niesamowity" (incredible), "hańba" (disgrace), "tragedia" (tragedy), exclamation marks, exaggeration.
- TAK: „Skandal! Radni podnieśli sobie pensje” (Scandal! Councillors raised their own salaries)
- TAK: „Dramatyczne sceny na dworcu” (Dramatic scenes at the station)
- TAK: „Niesamowity sukces polskich lotników!” (Incredible success of Polish airmen!)
- NIE: „Radni podnieśli wynagrodzenia o 20%” (Councillors raised salaries by 20%)
- NIE: „Katastrofa kolejowa pod Kutnem: 12 ofiar” (Railway disaster near Kutno: 12 victims): the name of an event, not emotional wording

## Real headlines from our data
- TAK: „Wyciekły tajne ustalenia opozycji. Tak podzielili stanowiska władzy. Sensacyjne nazwiska w grze!” (The opposition's secret deals leaked. This is how they split the posts. Sensational names in play!) (se.pl, 23.10.2023; forward-reference "tak", withheld names, emotion)
- TAK: „Szok! Emisja »Klanu« w TVP1 zawieszona. To pierwsza taka sytuacja w 25-letniej historii serialu” (Shock! "Klan" taken off TVP1. This is the first time in the series' 25-year history) (fakt.pl, 21.11.2022; emotion, forward-reference "To…")
- NIE: „MON podpisuje offset za miliard złotych. Chodzi o śmigłowce Apache” (Defence ministry signs a one-billion-zloty offset. It concerns Apache helicopters) (rp.pl, 5.08.2024; we know what happened)
- NIE: „Indonezja zerwała stosunki z Holandią” (Indonesia broke off relations with the Netherlands) (Głos Wielkopolski, 18.08.1960)
- NIE: „Walka z lichwą mięsną” (The fight against meat profiteering) (Robotnik, 1.06.1932)

## Decision rules
1. **Judge the headline alone**, without looking up the article and without knowing the newspaper.
2. **One device is enough for TAK.** Most headlines are NIE, and that is fine.
3. **When in doubt,** choose TAK or NIE as best you can. Do not skip a headline.
4. **Unreadable text:** some headlines come from automatic reading of old scans (OCR). If errors make judging impossible, write `1` in `nieczytelne`; you may then leave `clickbait` empty. Small typos ("Enropa") and old spelling ("Kurjer") are not a reason to mark it.
5. **Do not edit the headline text** or the `id` numbers.
6. Three people judge the same headline independently. Do not discuss your answers with others.

## Order of work
1. Read this guide (5 min).
2. Download your batch: Teams → Shared → clickbait_annotations → do_rozeslania → `paczka_XXX`, where XXX is the batch number you signed up for on the paper list in class (absent students get a number from us privately). One format is enough.
3. Each batch goes to three people, but each works **alone**: downloads the file, fills it in and returns it separately.
4. Go from the top. At the end, check that every row has TAK or NIE (an empty cell = no answer).
5. Add something at the **end** of the file name, e.g. `paczka_024_a.xlsx` (non-Polish speakers: `paczka_024_a_EN.xlsx`). Do not change the beginning `paczka_` or the number, and do not add your name. Upload the file to Teams → Shared → clickbait_annotations → finished_annotations.

## Notes
The annotation is **anonymous**: we do not collect names; a file has only a batch number. If your file has a consent field (ZGODA), you can skip it.

Some headlines from 1939–1945 come from the occupation press (German propaganda in Polish). We show them for research purposes only.

Contact: Anna Ostrowska, 01180729@pw.edu.pl
