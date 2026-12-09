# Exploratory Data Analysis (EDA) Summary

## 1. Corpus & Sample Overview
|   year | track   | volume           |   n_population |   n_sample |
|-------:|:--------|:-----------------|---------------:|-----------:|
|   2021 | main    | 2021.naacl-main  |            477 |         30 |
|   2022 | main    | 2022.naacl-main  |            442 |         30 |
|   2024 | main    | 2024.naacl-long  |            487 |         26 |
|   2024 | main    | 2024.naacl-short |             75 |          4 |
|   2025 | main    | 2025.naacl-long  |            637 |         27 |
|   2025 | main    | 2025.naacl-short |             81 |          3 |

## 2. Duplicate Checks
- Population checked: **2199** papers
- Exact `anthology_id` duplicates: **0**
- Normalized title duplicates: **0**
- Sample extracted texts hashed (SHA-256): **120**
- Exact text duplicate groups: **0** (first-500-char groups: **0**)

## 3. Length Distribution & Parsing Audit
- Extracted OK: **120/120** (failure rate: **0.0%**)
- Short papers (< 500 words): **0**
- Missing References heading: **0**
- Tokenizer: `regex_fallback (install tiktoken for exact BPE tokens)`

|   year |   n |   n_pages_mean |   n_pages_std |   n_pages_median |   n_pages_iqr |   n_pages_min |   n_pages_max |   n_words_mean |   n_words_std |   n_words_median |   n_words_iqr |   n_words_min |   n_words_max |   n_tokens_mean |   n_tokens_std |   n_tokens_median |   n_tokens_iqr |   n_tokens_min |   n_tokens_max |
|-------:|----:|---------------:|--------------:|-----------------:|--------------:|--------------:|--------------:|---------------:|--------------:|-----------------:|--------------:|--------------:|--------------:|----------------:|---------------:|------------------:|---------------:|---------------:|---------------:|
|   2021 |  30 |           12.4 |           4.6 |             12   |           4.8 |             5 |            25 |         7394.5 |        2709.3 |           7498   |        2638   |          2930 |         16546 |         10534.4 |         3957.8 |           10471   |         4105.2 |           4116 |          23429 |
|   2022 |  30 |           13   |           4.5 |             12.5 |           4.8 |             7 |            27 |         7837.9 |        2291.2 |           7800   |        2855.5 |          4040 |         12826 |         11097.8 |         3582.7 |           10757   |         4776.8 |           5533 |          19712 |
|   2024 |  30 |           16.6 |           6.3 |             15.5 |           8.2 |             7 |            34 |         9776.1 |        3473.9 |           9321.5 |        3634   |          3918 |         17461 |         14327.8 |         7000   |           12874.5 |         5351.5 |           5799 |          43204 |
|   2025 |  30 |           20.3 |           7.2 |             20   |           7.8 |             7 |            46 |        11611.2 |        3840   |          11272   |        3617   |          4122 |         25483 |         17293.2 |         6493.4 |           15865   |         4991.5 |           6036 |          42138 |

## 4. Label Distribution (Rule-Based Baseline, 0/1/2)
| group   | dimension   |   n |   count_0 |   pct_0 |   count_1 |   pct_1 |   count_2 |   pct_2 |
|:--------|:------------|----:|----------:|--------:|----------:|--------:|----------:|--------:|
| ALL     | limitations | 120 |        54 |    45   |         1 |     0.8 |        65 |    54.2 |
| ALL     | ethics      | 120 |        69 |    57.5 |         2 |     1.7 |        49 |    40.8 |
| ALL     | code        | 120 |        14 |    11.7 |        21 |    17.5 |        85 |    70.8 |
| ALL     | compute     | 120 |        41 |    34.2 |        54 |    45   |        25 |    20.8 |
| ALL     | checklist   | 120 |       120 |   100   |         0 |     0   |         0 |     0   |

## 5. Leakage Check
- Status: **PASS (0 overlaps)**
- Split sizes: `{'proto': 60, 'test': 36, 'val': 24}`
  - `proto__vs__test`: **0** overlapping IDs
  - `proto__vs__val`: **0** overlapping IDs
  - `test__vs__val`: **0** overlapping IDs

## 6. Comparison with Published Datasets
| Dataset                            | Venues & Years               | Corpus Size                 | Gold Sample           | Requirements                        | Pre-mandate Lim / Eth Rate                                      |
|:-----------------------------------|:-----------------------------|:----------------------------|:----------------------|:------------------------------------|:----------------------------------------------------------------|
| Ours (NAACL)                       | NAACL 2021-2025 (4 editions) | 2199 pop. / 120 PoC sample  | 150 (planned)         | 4 dimensions (Lim, Eth, Code, Comp) | Lim: 13.3% (rule baseline) | Eth (21-22): 35.0% (rule baseline) |
| Thaepprasit et al. (2026)          | ACL, EMNLP (2020-2025)       | 16,067 Limitations sections | 150 papers            | Limitations only                    | Lim: <10% voluntary pre-mandate                                 |
| Benotti & Blackburn (2022)         | ACL (2021-2022, long)        | 572 (ACL 2021)              | 90 ECS manually coded | Ethics section only                 | Eth: 15.7% (2021), 23.3% (2022)                                 |
| Karamolegkou et al. (2025) EthiCon | ACL Anthology (multi-year)   | 1,580 ethics statements     | Survey (N=200)        | Ethics statements only              | N/A (ethics-only corpus)                                        |

## Appendix: Gold Manual Annotations Label Distribution
|   year | dimension   |   n |   count_0 |   pct_0 |   count_1 |   pct_1 |   count_2 |   pct_2 |
|-------:|:------------|----:|----------:|--------:|----------:|--------:|----------:|--------:|
|   2021 | limitations |  24 |        13 |    54.2 |        10 |    41.7 |         1 |     4.2 |
|   2021 | ethics      |  24 |        17 |    70.8 |         1 |     4.2 |         6 |    25   |
|   2021 | code        |  24 |         3 |    12.5 |         2 |     8.3 |        19 |    79.2 |
|   2021 | compute     |  24 |        11 |    45.8 |         7 |    29.2 |         6 |    25   |
|   2022 | limitations |  25 |        10 |    40   |        10 |    40   |         5 |    20   |
|   2022 | ethics      |  25 |        14 |    56   |         3 |    12   |         8 |    32   |
|   2022 | code        |  25 |         5 |    20   |         3 |    12   |        17 |    68   |
|   2022 | compute     |  25 |         5 |    20   |         8 |    32   |        12 |    48   |
|   2024 | limitations |  27 |         1 |     3.7 |         1 |     3.7 |        25 |    92.6 |
|   2024 | ethics      |  27 |        15 |    55.6 |         2 |     7.4 |        10 |    37   |
|   2024 | code        |  27 |         5 |    18.5 |         4 |    14.8 |        18 |    66.7 |
|   2024 | compute     |  27 |        10 |    37   |         9 |    33.3 |         8 |    29.6 |
|   2025 | limitations |  21 |         0 |     0   |         1 |     4.8 |        20 |    95.2 |
|   2025 | ethics      |  21 |        10 |    47.6 |         1 |     4.8 |        10 |    47.6 |
|   2025 | code        |  21 |         2 |     9.5 |         2 |     9.5 |        17 |    81   |
|   2025 | compute     |  21 |        10 |    47.6 |         6 |    28.6 |         5 |    23.8 |
