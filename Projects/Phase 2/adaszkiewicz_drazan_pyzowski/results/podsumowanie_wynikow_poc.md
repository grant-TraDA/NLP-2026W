# Podsumowanie wyników eksperymentów Proof of Concept (PoC)

Dokument zestawia wyniki uzyskane w ramach eksperymentów Proof of Concept dla beztreningowego zapętlania warstw (*Training-Free Mid-Stack Looping*) modelu **`Qwen/Qwen3-4B`** na zbiorze testowym **`openai/gsm8k`**:
- **Test weryfikacyjny (Smoke Test, $N=3$):** `results/gsm8k_poc_smoke.json`
- **Pełny eksperyment PoC ($N=30$):** `results/gsm8k_poc.json`
- **Weryfikacja stabilizacji trajektorii (Mock 36L, $K \in \{1, 2, 4, 8\}$):** `results/poc_summary.json`

---

## 1. Konfiguracja eksperymentu i środowiska

| Parametr | Wartość |
|---|---|
| **Model bazowy** | `Qwen/Qwen3-4B` (rewizja: `1cfa9a7208912126459214e8b04321603b3df60c`) |
| **Architektura i liczba warstw** | Standardowy Transformer Pre-Norm, $N = 36$ warstw ($L_0 \dots L_{35}$) |
| **Zapętlany blok warstw** | `middle`: warstwy $[15, 18]$ ($W = 4$ warstwy) |
| **Badane liczby iteracji pętli** | $K \in \{1, 2\}$ ($D_{\text{eff}} = 36$ dla $K=1$; $D_{\text{eff}} = 40$ dla $K=2$) |
| **Tryb propagacji w pętli** | `naive` ($x_{k+1} = g(x_k)$) |
| **Obsługa KV-Cache** | `prefill_only = True` (*Prefill-Only Bypass* – zapis do `DynamicCache` tylko w $K$-tym obiegu pętli) |
| **Precyzja i kwantyzacja** | 4-bit (`bitsandbytes` NF4), obliczenia w `bfloat16` |
| **Ustawienia dekodowania** | Zachłanne (`do_sample = False`, `num_beams = 1`), `max_new_tokens = 512`, `enable_thinking = False` |
| **Zbiór danych** | `openai/gsm8k` (`split = test`, losowa próbka $N=30$ z `seed = 42`, rewizja `740312ad...`) |
| **Sprzęt** | NVIDIA GeForce RTX 3060 (12 288 MiB VRAM), CUDA 12.8, PyTorch `2.11.0+cu128` |

---

## 2. Weryfikacja poprawności implementacji (`gsm8k_poc_smoke.json`, $N=3$)

Przed uruchomieniem głównej ewaluacji przeprowadzono test integralności potoku na 3 zadaniach (`id = 1309, 228, 51`):
1. **Bitowa/tokenowa zgodność baseline'u (`unwrapped_k1_matches = 3/3`):**
   - Dla każdego z 3 zadań wygenerowane sekwencje tokenów modelu z nałożonym wrapperem `LoopedMidBlock` przy $K=1$ były **w 100% identyczne** z odpowiedziami oryginalnego, niezmodyfikowanego modelu `Qwen/Qwen3-4B`.
   - Potwierdza to, że wrapper nie wprowadza żadnych skutków ubocznych w przepływie tensorów, maskach atencji, pozycjach RoPE ani strukturze `DynamicCache`.
2. **Poprawność przełączania głębokości w miejscu (`reconfigure_loop`):**
   - Przełączenie z $K=1$ ($D_{\text{eff}} = 36$) na $K=2$ ($D_{\text{eff}} = 40$) odbyło się w pamięci GPU bez ponownego ładowania wag.
   - Na próbce 3 zadań oba warianty uzyskały wynik `2/3` (`66.67%`).

---

## 3. Wyniki ilościowe głównego eksperymentu (`gsm8k_poc.json`, $N=30$)

| Metryka | Baseline ($K=1$, $D_{\text{eff}}=36$) | Naive Looped ($K=2$, $D_{\text{eff}}=40$) | Zmiana bezwzględna ($\Delta$) | Zmiana względna (%) |
|---|---|---|---|---|
| **Poprawne odpowiedzi (`correct`)** | **26 / 30** | **26 / 30** | **0** (`+1` naprawione, `-1` zepsute) | 0.0% |
| **Dokładność (`accuracy`)** | **86.67%** | **86.67%** | **0.00 pp** | 0.0% |
| **Odstępstwa od formatu (`format_deviations`)** | **0 / 30** | **1 / 30** | **+1** (zadanie `id=54`) | — |
| **Błędy ekstrakcji (`unparseable`)** | **0 / 30** | **1 / 30** | **+1** (zadanie `id=54`) | — |
| **Średnia długość odpowiedzi (`mean_output_tokens`)** | 106.80 tok. | 134.47 tok. | **+27.67 tok.** | **+25.9%** |
| **Mediana latencji (`median_latency_sec`)** | 9.887 s | 10.815 s | **+0.928 s** | **+9.4%** |
| **Średnie FLOPs na pytanie (`mean_estimated_flops`)** | 1.641 TFLOPs | 1.957 TFLOPs | **+0.315 TFLOPs** | **+19.2%** |
| **Sumaryczne FLOPs (30 pytań)** | 49.240 TFLOPs | 58.703 TFLOPs | **+9.464 TFLOPs** | **+19.2%** |
| **Szczytowe zużycie pamięci (`peak_vram_mib`)** | 2819.98 MiB | 2864.73 MiB | **+44.76 MiB** | **+1.6%** |

> **Zgodność z formatem odpowiedzi:** Przy $K=1$ model w **30/30 (100%)** przypadkach poprawnie zakończył odpowiedź wierszem `Final answer: <number>` (`format_deviations = 0`, `unparseable = 0`). Przy $K=2$ model zachował format w **29/30 (96.7%)** przypadkach – jedyne odstępstwo od formatu (`format_deviations = 1`, tożsame z `unparseable = 1`) wystąpiło w zadaniu `id=54`, w którym naiwna pętla doprowadziła do zapętlenia tekstu i ucięcia odpowiedzi na limicie 512 tokenów przed wypisaniem linii końcowej.

### Rozbicie kosztu obliczeniowego: Prefill vs. Decode
- **Faza Prefill:** Zwiększenie liczby iteracji bloku $[15, 18]$ z $K=1$ do $K=2$ zwiększa liczbę efektywnych warstw prefillu z $36$ do $40$, co podnosi koszt samego przetwarzania promptu dokładnie o **+11.1%** (np. dla zadania `id=1309` z `0.789 TFLOPs` do `0.877 TFLOPs`).
- **Faza Decode:** Ponieważ zastosowano tryb `prefill_only=True`, koszt wygenerowania jednego nowego tokenu podczas dekodowania jest identyczny dla $K=1$ i $K=2$ ($36$ warstw). Obserwowany wzrost całkowitych FLOPs o **+19.2%** wynika z faktu, że zmodyfikowana reprezentacja po zapętlonym prefillu skłoniła model do generowania średnio o **25.9% dłuższych wyprowadzeń** (`134.5` vs `106.8` tokenów).

---

## 4. Analiza jakościowa (Case Studies)

Mimo identycznej dokładności zagregowanej (`26/30`), analiza poszczególnych odpowiedzi ujawnia wyraźny wpływ dodatkowej iteracji pętli na proces wnioskowania modelu:

### 4.1. Zadanie naprawione przez looping (`Wrong -> Right`, `id = 407`)
- **Treść zadania:** *Elliott chce zrobić 10 000 kroków dziennie. Połowę kroków zrobił w drodze do i ze szkoły, kolejne 1 000 kroków na krótkim spacerze z kolegą, a następnie poszedł pobiegać (jog), po czym zorientował się, że zostało mu jeszcze 2 000 kroków do celu. Ile kroków zrobił podczas biegu?*
- **Odpowiedź referencyjna:** **`2000`**
- **Zachowanie przy $K=1$ (Błędna odpowiedź: `4000`, 158 tokenów):**
  Model obliczył kroki ze szkoły ($5000$) i ze spaceru ($1000$), zsumował je do $6000$, odjął od $10000$ ($10000 - 6000 = 4000$) i **całkowicie pominął warunek końcowy** mówiący o pozostałych $2000$ kroków.
- **Zachowanie przy $K=2$ (Poprawna odpowiedź: `2000`, 331 tokenów):**
  Po dwukrotnym przetworzeniu promptu przez środkowy blok $[15, 18]$, model od razu ułożył kompletne równanie algebraiczne uwzględniające wszystkie warunki zadania:
  $$\frac{1}{2}x + 1000 + y = x - 2000$$
  Następnie podstawił $x = 10000$ i poprawnie wyznaczył $y = 5000 - 3000 = 2000$.

### 4.2. Zadanie zepsute przez looping (`Right -> Wrong`, `id = 563`)
- **Treść zadania:** *James kupuje świeczki urodzinowe dla swoich 2 synów. Jeden ma 12 lat, a drugi jest o 4 lata młodszy. Paczka 5 świeczek kosztuje \$3. Ile James wyda na świeczki?*
- **Odpowiedź referencyjna:** **`12`**
- **Zachowanie przy $K=1$ (Poprawna odpowiedź: `12`, 110 tokenów):**
  Model wykorzystał wiedzę zdroworozsądkową, że liczba świeczek urodzinowych odpowiada wiekowi dzieci ($12 + 8 = 20$ świeczek $\implies 20 \div 5 = 4$ paczki $\times \$3 = \$12$).
- **Zachowanie przy $K=2$ (Błędna odpowiedź: `3`, 136 tokenów):**
  Model poprawnie wyliczył wiek młodszego syna ($12 - 4 = 8$), ale wpadł w zjawisko **nadmiernego formalizmu (*overthinking*)**: stwierdził, że skoro w treści zadania nie napisano wprost, ile świeczek przypada na rok życia, to zakłada zakup dokładnie jednej paczki za \$3 (`Final answer: 3`).

### 4.3. Przypadek niestabilności naiwnego loopingu (`Repetition Collapse`, `id = 54`)
- **Treść zadania:** *Siostry Doubtfire wracają z 7 adoptowanymi kociętami. Matka dzwoni z informacją, że dwie domowe kotki właśnie się okociły: Patchy urodziła 3 razy więcej kociąt niż liczba adoptowanych, a Trixie urodziła 12. Ile kociąt ma teraz rodzina?* (Poprawna odpowiedź: **`40`**).
- **Zachowanie przy $K=1$ (`answer = 19`, 165 tokenów):**
  Model oznaczył liczbę adoptowanych kociąt jako zmienną $x$, zapominając podstawić $x=7$ z początku zdania, i zwrócił wyraz wolny równania $4x + 19 \to 19$.
- **Zachowanie przy $K=2$ (`answer = null`, `unparseable = 1`, 512 tokenów):**
  W trybie `mode="naive"` zaburzenie stanu ukrytego doprowadziło do **zapętlenia generacji tekstowej**. Model powtarzał w nieskończoność frazę:
  > *"But the problem says 'Patchy has had thrice the number of adopted kittens,' which is x. So, 3x = number of kittens from Patchy. Therefore, total kittens = 7 + 3x + 12 = 3x + 19..."*
  aż do osiągnięcia twardego limitu `max_new_tokens = 512` (czas generacji: `57.36 s`).

### 4.4. Pozostałe 2 błędy wspólne dla $K=1$ i $K=2$
- **`id = 1309` (ref: `2280`):** Przy $K=1$ błąd rachunkowy przy sumowaniu czterech składników ($750 + 430 + 700 + 300 = 2180$ zamiast $2280$); przy $K=2$ pominięcie jednego ze składników ($750 + 300 + 700 = 1750$).
- **`id = 209` (ref: `145`):** W obu przebiegach model błędnie zinterpretował wyrażenie słowne *"Twenty dozen"* (20 tuzinów = 240) jako $24 \times 12 = 288$.

---

## 5. Wnioski badawcze i powiązanie z literaturą (`SOTA/main.tex`)

1. **Empiryczne potwierdzenie niestabilności *Naive Looping*:**
   Uzyskane wyniki na prawdziwym modelu `Qwen3-4B` (wydłużenie odpowiedzi o **+25.9%** oraz przypadek *repetition collapse* w zadaniu `id=54`) w połączeniu z testem syntetycznym `results/poc_summary.json` (gdzie norma logitów dla `naive` rośnie z `1070.0` przy $K=1$ do `2296.1` przy $K=8$, podczas gdy dla `damped_euler` pozostaje stabilna na poziomie `1086.8`) potwierdzają główną tezę z przeglądu literatury: **naiwne powtarzanie warstw zamrożonego modelu wypycha reprezentacje poza rozkład (*out-of-distribution*)**.
2. **Potencjał w wielokrokowym wnioskowaniu algebraicznym:**
   Przykład `id=407` pokazuje, że nawet pojedynczy dodatkowy obieg środkowych warstw $[15, 18]$ w fazie prefillu potrafi pomóc modelowi połączyć odległe warunki zadania w poprawne równanie algebraiczne tam, gdzie baseline $K=1$ gubi jeden z warunków.
3. **Efektywność pamięciowa `Prefill-Only Bypass`:**
   Szczytowe zużycie pamięci VRAM wyniosło zaledwie **~2.80 GB** (wzrost o 45 MiB, tj. **+1.6%** względem $K=1$), co dowodzi, że pominięcie zapisu do `DynamicCache` w pośrednich krokach pętli pozwala bezpiecznie badać większe głębokości rekurencji ($K \in \{2, 4, 8\}$) na karcie z 12 GB VRAM.
4. **Rekomendacja do dalszych eksperymentów (Faza 2):**
   W kolejnym kroku należy zestawić przebieg `mode="naive"` z `mode="damped_euler"` oraz `mode="uniform_avg"` na tym samym podzbiorze pytań, aby zweryfikować, czy tłumienie Eulera eliminuje przypadek degeneracji tekstu (`id=54`) przy zachowaniu zysku na zadaniach wielokrokowych (`id=407`).
