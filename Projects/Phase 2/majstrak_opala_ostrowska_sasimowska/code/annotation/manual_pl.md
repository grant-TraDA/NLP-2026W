# Instrukcja anotacji: czy nagłówek jest clickbaitem?

*Wersja 1.1 (18.11.2026). Projekt NLP, temat 1: nagłówki prasy polskiej 1918–dziś.*

## Zadanie w skrócie
Dostajesz paczkę ze **100 nagłówkami** polskich gazet i portali informacyjnych z lat 1918–2025. Przy **każdym** nagłówku wybierz w kolumnie `clickbait` **TAK** albo **NIE**. **Uzasadnienie nie jest potrzebne.** Nie zostawiaj pustych pól (wyjątek: nagłówki nieczytelne, patrz niżej). Praca zajmuje nie więcej niż godzinę (mniej niż minuta na nagłówek).

Paczka jest w trzech formatach o tej samej treści; wybierz jeden i oddaj tylko ten plik:

- `paczka_XXX.xlsx` (Excel): listy rozwijane TAK/NIE, najmniej pomyłek,
- `paczka_XXX.docx` (Word): tabela, wpisz TAK/NIE w kolumnie clickbait,
- `paczka_XXX.txt` (Notatnik): po każdym nagłówku wpisz odpowiedź po dwukropku, np. `clickbait: TAK`.

Pola do wypełnienia:

| kolumna | co wpisać |
|---|---|
| `id` | nic (numer nagłówka) |
| `naglowek` | nic (tekst nagłówka) |
| `clickbait` | **TAK** albo **NIE** (w Excelu z listy rozwijanej) |
| `nieczytelne` | **1**, jeśli tekst jest tak zniekształcony, że nie da się go ocenić; inaczej puste |

Nie podajemy gazety ani roku, żeby nie sugerować odpowiedzi. Część nagłówków pochodzi z OCR starych skanów i może zawierać literówki.

## Czym jest clickbait w tym zadaniu
**Nagłówek-przynęta wzbudza ciekawość lub emocje kosztem informacji:** zamiast powiedzieć, co się stało, skłania do czytania dalej. Nie oceniamy:
- czy nagłówek jest **prawdziwy**,
- czy temat jest **poważny** albo sensacyjny (krwawa zbrodnia opisana rzeczowo to nie chwyt),
- **stylu epoki** (archaiczna pisownia, np. „Kurjer”, „djabeł”, to nie chwyt),
- poglądów politycznych ani propagandy jako takiej. Propagandowy nagłówek to clickbait tylko wtedy, gdy używa któregoś z chwytów opisanych niżej.

## Kiedy TAK: cztery typowe chwyty
Wystarczy **jeden** z poniższych chwytów, żeby wybrać TAK. Nie zaznaczasz, który to chwyt; opis służy tylko do podjęcia decyzji.

### 1. odesłanie do dalszej treści
Nagłówek wskazuje na coś, czego nie nazywa, np. przez „to”, „ten”, „tak”, „oto”, „dlaczego”, „jak”, „kto”, „co” albo przez dwukropek lub wielokropek zapowiadający dalszą część. Informację zna dopiero ten, kto przeczyta tekst.
- TAK: „Oto co zrobił minister po powrocie z Paryża”
- TAK: „To odkrycie zmieni medycynę”
- TAK: „Dlaczego ceny chleba rosną? Odpowiedź zaskakuje”
- NIE: „Minister wrócił z Paryża; rozmowy o kredycie zakończone” (wiadomo, co się stało)
- NIE: „Dlaczego Sejm odrzucił ustawę: brak większości” (pytanie od razu ma odpowiedź)

### 2. luka ciekawości
Nagłówek celowo pomija kluczową informację (kto, co, ile, jaki wynik), podkreśla tajemnicę lub zaskoczenie („nieoczekiwany”, „sekret”, „nikt się nie spodziewał”, „wiemy, kto…”).
- TAK: „Tajemnicza wizyta w Belwederze”
- TAK: „Nikt się tego nie spodziewał. Niezwykły finał procesu”
- TAK: „Znany aktor zdradza swój sekret”
- NIE: „Wizyta ambasadora Francji w Belwederze” (wiadomo kto i gdzie)
- NIE: „Proces zakończony wyrokiem uniewinniającym”

*Uwaga:* odesłanie i luka ciekawości często występują razem; to nadal jedno TAK.

### 3. zwrot do czytelnika
Nagłówek mówi do czytelnika: forma „ty”, „wy”, „Pan/Pani”, tryb rozkazujący, pytanie skierowane do odbiorcy.
- TAK: „Sprawdź, czy twoje oszczędności są bezpieczne”
- TAK: „Obywatele! Wszyscy do urn”
- TAK: „Czy wiesz, co jesz?”
- NIE: „Rząd apeluje o udział w wyborach” (relacja o apelu, nie zwrot do czytelnika)
- NIE: „Czy Polska przystąpi do paktu?” (pytanie retoryczne bez zwrotu do odbiorcy; może być innym chwytem)

### 4. nacechowanie emocjonalne
Słowa silnie wartościujące lub budzące emocje ponad potrzebę informacji: „szok”, „dramat”, „skandal”, „horror”, „niesamowity”, „hańba”, „tragedia”, wykrzykniki, przesada.
- TAK: „Skandal! Radni podnieśli sobie pensje”
- TAK: „Dramatyczne sceny na dworcu”
- TAK: „Niesamowity sukces polskich lotników!”
- NIE: „Radni podnieśli wynagrodzenia o 20%”
- NIE: „Katastrofa kolejowa pod Kutnem: 12 ofiar” (to nazwa zdarzenia, nie nacechowanie)

### Przykłady prawdziwych nagłówków z naszego zbioru
- TAK: „Wyciekły tajne ustalenia opozycji. Tak podzielili stanowiska władzy. Sensacyjne nazwiska w grze!” (se.pl, 23.10.2023; odesłanie „tak”, przemilczenie nazwisk, emocje)
- TAK: „Szok! Emisja »Klanu« w TVP1 zawieszona. To pierwsza taka sytuacja w 25-letniej historii serialu” (fakt.pl, 21.11.2022; emocje, odesłanie „To…”)
- NIE: „MON podpisuje offset za miliard złotych. Chodzi o śmigłowce Apache” (rp.pl, 5.08.2024; wiadomo, co się stało)
- NIE: „Indonezja zerwała stosunki z Holandią” (Głos Wielkopolski, 18.08.1960)
- NIE: „Walka z lichwą mięsną” (Robotnik, 1.06.1932)

## Reguły decyzyjne
1. **Oceniaj sam nagłówek**, bez szukania artykułu i bez wiedzy, z jakiej jest gazety.
2. **Jeden chwyt wystarczy na TAK.** Większość nagłówków to NIE i to jest w porządku.
3. **Wątpliwość:** zdecyduj TAK albo NIE według najlepszej oceny. Nie pomijaj nagłówka.
4. **Nieczytelny tekst:** część nagłówków pochodzi z automatycznego odczytu starych skanów (OCR). Jeśli błędy uniemożliwiają ocenę, wpisz `1` w kolumnie `nieczytelne`; pole `clickbait` możesz wtedy zostawić puste. Drobne literówki („Enropa”) i dawna pisownia („Kurjer”) nie są powodem do zaznaczenia.
5. **Nie poprawiaj tekstu** nagłówków ani numerów `id`.
6. Ten sam nagłówek oceniają trzy osoby, niezależnie. Nie konsultuj ocen z innymi.

## Kolejność pracy
1. Przeczytaj tę instrukcję (5 min).
2. Pobierz swoją paczkę: Teams → Shared → clickbait_annotations → do_rozeslania → `paczka_XXX`, gdzie XXX to numer paczki, przy którym zapisałeś(-aś) się na papierowej liście na zajęciach (nieobecni dostają numer od nas prywatnie). Wystarczy jeden format.
3. Każdą paczkę dostają trzy osoby, ale każda pracuje **sama**: pobiera plik, wypełnia go i oddaje osobno.
4. Idź po kolei od góry. Pod koniec sprawdź, czy przy każdym wierszu jest TAK albo NIE (pusta komórka = brak oceny).
5. Dopisz coś na **końcu** nazwy pliku, np. `paczka_024_a.xlsx` (nie zmieniaj początku `paczka_` ani numeru, nie wpisuj imienia), i wgraj go do Teams → Shared → clickbait_annotations → finished_annotations.

## Uwagi
Anotacja jest **anonimowa**: nie zbieramy imion, plik ma tylko numer paczki. Jeśli w pliku jest pole zgody (ZGODA), możesz je pominąć.

Niektóre nagłówki z lat 1939–1945 pochodzą z prasy okupacyjnej (propaganda niemiecka w języku polskim). Pokazujemy je wyłącznie w celach badawczych.

Kontakt: Anna Ostrowska, 01180729@pw.edu.pl
