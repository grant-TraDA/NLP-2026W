# Phase 2 reproducibility check

On 9 December 2026, Codex tested a clean clone of `main` at
`a61eeb2ddb3172601bad9ec3a3d2314fab764f2e` on Windows 10 (build 19045),
with Git 2.56.1, Python 3.12.16 and pandas 3.1.2. The remote did not advertise
`phase-2` and `git clone --branch phase-2 --single-branch` exited with
`Remote branch phase-2 not found in upstream origin`.

## Public clickbait statistics

In the clean `main` clone, dependency installation from `requirements.txt`
and editable installation succeeded with `uv` and the CPU build of PyTorch.
`python scripts/clickbait_rates.py` exited with status 0 and matched the README
for all six rows using the public aggregated labels.

| Round | Period | Headlines | Majority clickbait (95% CI) | Krippendorff's α |
|---|---|---:|---|---:|
| class | 1918–39 | 448 | 29.8% (25.8%–33.9%) | 0.254 |
| class | 1939–45 | 449 | 23.1% (19.4%–26.8%) | 0.323 |
| team | 1945–89 | 449 | 5.9% (3.8%–8.0%) | 0.383 |
| team | 1989–now | 450 | 27.2% (23.1%–31.2%) | 0.357 |
| team control | 1918–39 | 30 | 10.0% (0.0%–23.3%) | 0.209 |
| team control | 1939–45 | 30 | 23.3% (10.0%–40.0%) | 0.270 |

On the original commit, `pytest` yielded **81 passes and two failures**.
The DOCX and TXT tests failed because pandas 3 inferred a string dtype and
converted missing answers from `None` to `NaN`. The two readers now specify
the object dtype to preserve the existing return values, and all 83 tests pass
with the correction. The period counts in
`reports/review/summary.csv` add up to 2,394 manually reviewed rows
(636 + 595 + 513 + 650).

## TF-IDF classifier

The original baseline command required two local inputs. The public
command now uses the released headline text, issue and vote counts from
`data/labels/labels_per_headline.csv`. It selects the 1918–45 class round
and uses the sign of `yes - no` among readable votes, excluding ties.
This yields 943 headlines from 196 issues.

The fold assignment reconstructed from the original GroupKFold tie-breaking
order is stored in `data/labels/tfidf_issue_folds.csv`. Recent scikit-learn
versions use a stable sort for equal-sized issue groups, which changes fold
membership when recalculated. The published assignment has test folds of
189, 189, 189, 188 and 188 headlines, with each issue assigned to a single fold.

```sh
python scripts/baseline_tfidf.py --out reports/baseline_tfidf_reproduced.csv
```

With the published inputs, the baseline reproduces **0.6236 ± 0.0282
macro-F1** and both period-transfer scores, **0.5824** and **0.5291**.
The length-only control also matches the stored result. The supplied local
key and individual labels assigned some item IDs to different periods.
The optional local mode rejects that mismatch.

## HerBERT runtime and memory

| Model | Training time | Inference time | RSS / peak memory |
|---|---|---|---|
| HerBERT base | Unmeasured | Unmeasured | Unmeasured |

The inspected repository and supplied project materials did not contain a
training entry point, a run configuration with three agreed seeds, or a
confirmed input split for the raw and manually checked text variants.
