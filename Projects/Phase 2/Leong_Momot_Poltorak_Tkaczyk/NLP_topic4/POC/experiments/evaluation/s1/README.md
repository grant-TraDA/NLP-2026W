# S1 evaluation history

This directory records the development of S1, from the first passage rules to sentence-level L-b with intellectual attribution. Every numbered run uses the same ten development papers. The ablations use the same inputs and sentence IDs as their base stages.

## Development timeline

| Stage | What changed | Pilot verdicts for L | Positive L-b sentences | Reproduction |
|---|---|---|---:|---|
| **Design and PoC** | The project proposed a heading-and-keyword baseline for L, D, E, and H. The PoC prepared masked PDFs and retrieved candidate evidence for review. The early plan mentioned GROBID. The tested pipeline extracts page text with `pypdf`. | — | — | [Phase 2 report](../../../../report/phase2.tex) · [PoC preparation](../../../scripts/prepare_documents.py) |
| [01 · Initial rules](archives/01-initial.json.gz) | The initial broad passage detector marked L-a and L-b present in every pilot paper. This exposed the risk of treating weak cues such as heading words and broad phrasing as enough to establish a concrete limitation. | 10 `COMPLETE` | — | Archived predictions |
| [02 · First pilot repeat](archives/02-pilot.json.gz) | The pilot repeated the broad rules after adding controlled checks. It preserved the same S1 detail results, criterion verdicts, and evidence IDs as stage 01. | 10 `COMPLETE` | — | Archived predictions |
| [03 · Lexical review](archives/03-lexical-review.json.gz) | The passage-level L-b rule became more selective about own-work scope or failure. Four papers retained L-b support. Six papers with only the heading received `PARTIAL`. Early aggregation also allowed partial findings for D, E, and H. | 4 `COMPLETE`, 6 `PARTIAL` | — | Pinned passage rules with a verified aggregation projection |
| [04 · Standalone, conservative S1](archives/04-independent.json.gz) | Detection and evidence for the eight details stayed the same as in stage 03 on this pilot. The criterion aggregation changed. Heading-only L moved to `UNCLEAR`, and D, E, and H returned `UNCLEAR` in these ten papers. | 4 `COMPLETE`, 6 `UNCLEAR` | — | Pinned passage implementation |
| [05 · Sentence-level L-b](archives/05-sentence.json.gz) | The Kilicoglu adaptation added limitation zones and per-sentence decisions using regexes, spaCy lemmas, POS tags, and dependencies. It required a specific weakness, omission, or restriction attributable to the current work. | 8 `COMPLETE`, 2 `UNCLEAR` | 23 | Pinned sentence detector with attribution disabled and a verified aggregation projection |
| [06 · Restore L PARTIAL](archives/06-sentence-partial.json.gz) | Exactly one present detail, L-a or L-b, became `PARTIAL` for criterion L. The 6,139 sentence labels are identical to stage 05. | 8 `COMPLETE`, 2 `PARTIAL` | 23 | Pinned sentence detector with attribution disabled |
| [07 · Intellectual attribution](archives/07-attribution.json.gz) | The Teufel and Moens adaptation separates the owner of the limitation from the author who reports it. It distinguishes current work, the same authors' previous work, other work, general background, and unresolved ownership. An external resource can still qualify when the sentence links it to an adverse effect on the current study. The audit notebook traces accepted and rejected candidates. | 7 `COMPLETE`, 3 `PARTIAL` | 16 | Pinned current implementation |
| [08 · Scientific entity registry](archives/08-entity-registry.json.gz) | The diagnostic registry records typed noun-phrase mentions, links exact typed names, and reports ownership separately from the role in the current study. The registry does not feed into the current classifier. | 7 `COMPLETE`, 3 `PARTIAL` | 16 | Pinned diagnostic implementation |
| [09 · Docling input](archives/09-docling.json.gz) | Layout-aware extraction with source-verified spacing, using the same ten PDFs and checklist masks as the S2 Docling pilot. | 6 `COMPLETE`, 4 `PARTIAL` | 16 | Development run and archived predictions |

A dash in the sentence column means the run classified passages and produced no sentence labels. The historical records for stages 01 and 02 include source hashes, but the matching full source snapshots were not recovered. Both can be replayed exactly from their recorded S1 outputs. Replaying a record does not rerun its original detector. Stage 03 has two recorded runs, `pilot-review` and `pilot-lexical-review`, with identical S1 paper results. The archived copy comes from `pilot-review`.

The [PoC report](../../../results/summary.json) records preparation for all ten development papers. The [controlled-check record](../../results/controlled-checks.json) records 11 passing rule cases and the illustrative evidence ranks. Neither measures real-paper accuracy.

For the research rationale, see the [initial evaluation review at the passage-baseline revision](https://github.com/JakubPoltorak147/NLP_topic4/blob/35518426888223c090d8817d1df77900806837d2/experiments/initial_evaluation_review.md), the [earlier controlled evidence notebook](../../notebooks/S1_evidence_evaluation.ipynb), and the [L-b attribution method and source mapping](../../LB_ATTRIBUTION.md). The [current walkthrough](../../notebooks/S1_rule_based.ipynb) prints the final hits and explains the decisions.

The [Docling input manifest](inputs/pilot-docling.json) records the exact page-cache digests. All ten differ from stage 08, and the number of segmented sentences changes from 6,139 to 7,470. Sentence IDs are compared only within one extraction profile. At criterion level, `2023.acl-long.489` moves from `COMPLETE` to `PARTIAL` for L, and D, E, and H remain `UNCLEAR` for all ten. The five new snapshots cover adapted S1, legacy S1, and the attribution, zone, and previous-context ablations. The full methodology, artifact, experiment, and human-study diagnostics are in local runs. Source file digests are recorded in the snapshots. Stage 09 can be recomputed from the pinned source revision and the matching Docling cache. The [nine run summaries](../../results/s1-docling-pilot.json) include criterion predictions and diagnostic candidate counts.

## What the pilot evidence shows

- **Stage 06 → 07.** Nine previous positive sentences became negative and two newly recognized restrictions became positive. Removed hits included descriptions of external DANN methods, an experimental advantage, descriptions of generating hallucinated examples, and mentions of decoder-only architectures. The two additions described explicit restrictions on study domains and dataset coverage. One previously positive sentence about a drop in predictive confidence became ambiguous because ownership was unresolved.
- **Stage 07 → 08.** Across ten papers, the registry recorded 1,893 entity records and 2,499 mentions. Of those records, 143 had explicit names and 1,614 had ambiguous ownership. All 6,139 original sentence records, criterion verdicts, and evidence were identical. The [registry walkthrough](../../notebooks/S1_rule_based.ipynb) shows the derivation and real examples. The count includes descriptive mentions kept as separate records, so it is not an estimate of distinct scientific objects.
- **[A1 · No limitation zones](archives/a1-no-zones.json.gz).** Disabling zones in stage 06 reduced positive sentences from 23 to 19. Four decisions changed, and paper-level verdicts stayed at eight `COMPLETE` and two `PARTIAL`.
- **[A2 · No previous-sentence context](archives/a2-no-context.json.gz).** Disabling context in stage 07 changed ownership on 115 sentences, rhetorical roles on 111, and predicate traces on two. The 16 positive decisions and the paper-level verdicts stayed the same. This pilot result does not establish that context is irrelevant. Controlled examples exercise cases where recovering the referent changes the decision.

These are prediction counts and development observations. Precision, recall, and F1 require independent sentence annotations. An evaluation set should include rejected candidates and sentences with no candidate, because the latter can contain missed limitations. Keep paper-level criterion labels separate from sentence-level L-b labels, and use the same masked input and sentence IDs across variants.

## Files and reproduction

- [stages.json](stages.json) records the source revision, CLI arguments, and any aggregation projection for each stage.
- [inputs/pilot.json](inputs/pilot.json) freezes the manifest digest, paper roles, PDF digests, and exact `pages.json` digests.
- [results/papers.csv](results/papers.csv) contains the label for each paper and criterion, L-a and L-b statuses, L-b hit counts, and sentence counts when available.
- [results/entities.csv](results/entities.csv) contains registry totals per paper. The stage 08 snapshot contains the individual entity records and mention spans.
- [results/criteria.csv](results/criteria.csv) aggregates each criterion by stage. [results/comparisons.csv](results/comparisons.csv) compares aligned sentence runs. [results/sentence-changes.csv](results/sentence-changes.csv) identifies every changed binary decision.
- [archives/](archives/) contains gzip-compressed JSON snapshots with the runner's recorded settings, criterion and detail decisions, evidence locators, and any sentence decisions and predicate traces. Sentence text is represented by its locator and SHA-256 digest. The bundle does not copy the full extracted articles. A recomputation also writes the normal runner JSON containing the original text to `raw/`.
- [history.py](history.py) replays snapshots, recomputes from pinned Git sources in a temporary directory, verifies each paper against its archived output, and regenerates the CSV tables. It checks the input bytes before running and compares the saved decisions, locators, and sentence hashes after running. Runtime measurements and source hashes are provenance rather than part of the prediction comparison.

Run from the root of the Git checkout with Python 3.11 or later. Each `--output` below names a new directory.

```bash
python POC/experiments/evaluation/s1/history.py list
python POC/experiments/evaluation/s1/history.py replay 01-initial --output POC/experiments/runs/history-01
python POC/experiments/evaluation/s1/history.py index --output POC/experiments/runs/history-tables

python -m pip install -r POC/experiments/requirements-lb.txt
python POC/experiments/evaluation/s1/history.py recompute 07-attribution \
  --output POC/experiments/runs/history-07
```

Historical pypdf stages use `POC/data/assessment-pypdf` when available. The current Docling preparation uses `POC/data/assessment`. Use `--cache` to point to a different copy of the exact pilot cache and `--repo` to select the Git checkout containing the pinned objects. Use `recompute <stage>` for pinned revisions or a matching working copy. Use `replay <stage>` to restore an archive without running the classifier.

If the pilot cache is missing, recover the original PDFs and use the pinned preparation script in a separate directory. This avoids overwriting assessment inputs in the working checkout.

```bash
s1_input_dir=$(mktemp -d)
git archive 35518426888223c090d8817d1df77900806837d2 \
  POC/collection/download_sample.py POC/data/manifest.csv POC/data/manifest_eval.csv \
  POC/scripts/prepare_documents.py POC/requirements.txt | tar -xf - -C "$s1_input_dir"
python -m pip install -r "$s1_input_dir/POC/requirements.txt"
python "$s1_input_dir/POC/collection/download_sample.py" --roles development development_H
python "$s1_input_dir/POC/scripts/prepare_documents.py"
python POC/experiments/evaluation/s1/history.py recompute 07-attribution \
  --cache "$s1_input_dir/POC/data/assessment" --output POC/experiments/runs/history-07-fresh
```

Regenerating the cache from the ten existing source PDFs with `pypdf==7.0.1` reproduced every frozen page digest. The runner verified all seven runnable stages and ablations against the archived predictions.

To score a sentence-level run, use `python POC/experiments/score.py --lb-sentences --run <recompute-output>/raw --references <gold.jsonl>`. Each reference contains `paper_id`, `pages_sha256`, `sentence_id`, and a human `label`. The stage 05 projection affects paper-level L only, so sentence scoring uses the same labels as the underlying raw run. Use the archived projected decisions if comparing its paper-level verdicts.

To extend the history, pin the new revision and CLI arguments in `stages.json`. Run the variant on these inputs, then use `history.py capture --run <run-directory> --output <new-directory>` to create a snapshot. Pass `--inputs inputs/pilot-docling.json` with the full path for the Docling profile. Rename the emitted archive to the stage ID under `archives/` and regenerate the CSV tables with `index`. Record why the variant was introduced and which behavior changed.
