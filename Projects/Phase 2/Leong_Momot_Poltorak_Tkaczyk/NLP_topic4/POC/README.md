# ACL/EACL reporting-audit pilot

This implements the ten-paper development pilot described in the [Phase 2 report](../report/phase2.tex). It prepares real papers, checklist-masked assessment copies, evidence suggestions, independent rating forms and reproducible corpus statistics. Human annotation is pending. No machine output is presented as a human label, compliance finding or system-vs-human result.

## Get the papers (after cloning or pulling)

PDFs and generated reading copies are not in git. The sample itself (60 papers) is fixed in `data/manifest.csv` (development, 10) and `data/manifest_eval.csv` (main 40 + supplement 10). From the project root:

```bash
git pull
python -m pip install -r POC/requirements.txt
python POC/collection/download_sample.py              # 60 PDFs from aclanthology.org, ~150 MB, SHA-256 checked
python POC/scripts/run_poc.py                         # masked reading copies + evidence for the 10 development papers
python POC/scripts/build_annotation_guides.py         # paper guides linked from START_*.html (keeps your notes)
```

`download_sample.py` only downloads; it never re-draws the sample. It skips files that are already present with the right checksum, so it is safe to rerun. If it reports `MISMATCH`, the Anthology has replaced that PDF: tell the team instead of working around it. To fetch only part of the sample: `--roles development development_H`.

Rules for everyone:

- **Do not open held-out originals** (`data/originals/` files of main and supplement papers) before you rate them. They are unmasked: ACL 2023 papers print the authors' checklist. Raters read `data/assessment/<paper_id>/assessment.pdf`, which exists only for development papers so far.
- Do not run `collection/collect.py`: it re-downloads the Anthology XML and rewrites the frames that fix the sample.
- Do not merge `manifest_eval.csv` into `manifest.csv`; that would give held-out papers evidence hints before the systems are frozen.
- For the EDA notebook: `python -m pip install -r POC/requirements-eda.txt`, then open `POC/EDA.ipynb`.

## Start here

Open **`START_A.html`** for Marcus; teammates use `START_B.html`, `START_C.html`, or `START_D.html`. These local pages link each person's five papers, consolidated paper guides and separate draft note files. Read **`TEAM_ANNOTATION_GUIDE.docx`** once (also available as HTML and plain text). No server or account is needed.

Historical requirements are being consolidated by a teammate. The guides expose the current provisional mappings with source/version/status information. Collect evidence now and keep labels draft until the team agrees the applicable requirement version. The generator does not alter the requirement register or existing workbooks, and it preserves existing draft notes.

Each `evidence/<paper_id>/annotation_guide.html` combines its historical summaries, codebook checks, label rules, paper links and evidence hints. The corresponding text guide contains the summaries too. Evidence hints remain AI-assisted navigation, not completed human labels.

1. Read `TEAM_ANNOTATION_GUIDE.docx` and your paper guide. Consult `rubric/codebook.md` for edge cases.
2. Rater A is Marcus. Use only `annotation/per_rater/rater_A.xlsx` for your initial judgments. The other members use B, C and D. Every person has five papers/twenty criterion rows.
3. Trial 1 is `2023.acl-long.308`, assigned to A/B. Trial 2 is `2026.eacl-long.59`, assigned to C/D. Complete these before revising the rubric or starting the other eight papers.
4. Read assessment PDFs under `data/assessment/<paper_id>/assessment.pdf`. Original page numbers are preserved: detected checklist pages are blank. Inspect the copy before rating and report any declaration exposure. Masking has been checked at text level for the first two papers; it still needs human inspection.
5. Draft your own observations under `annotation/notes/<rater>/<paper_id>.txt`; each rater has a separate copy. Confirmed records can later be transcribed into the existing workbook. Reading guides and retrieval candidates are assistance, not labels; record their use. Individual evidence searches remain necessary.
6. Preserve original ratings, adjudicate with a non-rater, and reveal declarations afterward. Separate forms are provided for each stage.

## Reproduce the cached experiment

Use Python 3.11+ with Poppler (`pdftotext`) available on PATH. Install dependencies with `python -m pip install -r POC/requirements.txt` from the project directory. Preparation masks checklist pages with PyMuPDF and extracts text with Docling. The archived pypdf setup can reproduce historical input caches.

```powershell
python POC/scripts/run_poc.py
python POC/scripts/validate_annotations.py --output POC/annotation/validation_report.json
```

The first command runs without network access using the downloaded manifest and PDFs. It writes `results/corpus_eda.csv`, `results/preparation.json`, `results/summary.json`, and `results/human_agreement.csv`. It never refreshes or overwrites rating workbooks. Missing human data produces blank agreement values and an explicit `NO_HUMAN_RESULTS_YET` status, not invented scores. Invalid records suppress agreement metrics.

The second command checks the four independent workbooks. An unfinished but structurally valid template is `INCOMPLETE`; use `--require-complete` when the whole pilot must be complete. Validation checks record structure and consistency, not whether a person actually inspected the evidence. The validator covers raw ratings; human review of adjudication and declaration matching remains required.

To recreate blank workbooks before anyone enters judgments:

```powershell
python POC/annotation/generate_workbooks.py
```

The generator refuses to replace entered human work. Workbooks are the canonical editing interface; `ratings_template.csv` is an alternative template, not an additional set of observations to merge with identical workbook rows.

After the teammate's consolidated requirements have been reviewed and integrated into `rubric/policy_register.csv`, refresh the navigation guides with:

```powershell
python POC/scripts/build_annotation_guides.py
```

This rebuilds generated guide pages and team instructions while preserving existing human note files and rating workbooks. Notes retain their original requirement snapshot; review affected annotations when requirements change. If paper extraction or evidence retrieval is rerun, rerun this guide builder afterward so the page hints reflect the latest candidate files.

## Data acquisition and selection

`collection/collect.py` obtains official Anthology XML metadata, saves full ordered frames, ranks IDs by SHA-256 of UTF-8 `42|AnthologyID`, screens long-main eligibility, and downloads sources. Seven development papers are the first eligible in each report-defined stratum. Three additional development papers come from the pinned ConfReady ACL2023 Main-long D1-Yes frame, checked against the printed instrument. Consult `collection/` notes and `data/manifest.csv` for acquisition status, URLs, hashes and limitations. Separate public checklist attachments are kept apart from assessment inputs.

```powershell
python POC/collection/collect.py
```

This requires internet access. Inspect the acquisition notes before rerunning: data snapshots can change, and sample/status updates should be reviewed before any human work is reused. Do not rerun template generation after adding annotations. All papers in `data/manifest.csv` are development data and must be excluded from future evaluation.

### Held-out sample (main 40 + supplement 10)

`collection/collect_main.py` draws the held-out papers from the same frames. It first verifies the frame snapshot against `data/acquisition_checksums.csv` (after CRLF normalisation; the repository copies lost their Windows line endings), then reproduces the ten development papers from an empty registry as a check, and only then draws. Roles are filled in a fixed order (development, H development, main, supplement); a paper already assigned to an earlier role is skipped and the next hash rank is taken. Eligibility: long-paper volumes only, chair reports and front matter removed before ranking, and in the mixed EACL 2023 volume more than five body pages before References. Supplement candidates must show a ticked D1 box in the printed ACL 2023 checklist.

```powershell
python POC/collection/collect_main.py                 # dry run: no network, nothing written
python POC/collection/collect_main.py --fetch         # download only the PDFs needed for eligibility/D1 decisions
python POC/collection/collect_main.py --write         # freeze data/manifest_eval.csv and data/frames/eval_selection_log.csv
python POC/collection/collect_main.py --download --write   # fetch PDFs of all selected papers, record SHA-256
```

`EDA.ipynb` needs extra packages: `python -m pip install -r POC/requirements-eda.txt`.

Outputs: `data/manifest_eval.csv` (50 papers, role, frame and rank, URLs, POSIX paths, download status, SHA-256) and `data/frames/eval_selection_log.csv` (every rank inspected, with its decision: `TAKE`, `SKIP_ALREADY_ASSIGNED`, `SKIP_INELIGIBLE`). `--write` refuses to overwrite a manifest that lists a different sample. Printed-checklist verifications for held-out papers go to `data/declarations_eval/` (git-ignored), never to annotation inputs.

Leakage control: held-out papers are listed only in `manifest_eval.csv`. `run_poc.py`, `prepare_documents.py` and the guide builder read `manifest.csv`, so they produce no evidence hints, guides or masked copies for held-out papers. Do not merge the two manifests before the systems are frozen (F4); EDA on held-out papers is limited to aggregate structural statistics.

## Outputs and limits

- `rubric/`: practical codebook, criterion definitions, historical source/mapping register. AI-verified sources still require human confirmation. Unresolved historical mappings do not justify venue-compliance claims.
- `annotation/`: equal assignments, independent blank workbooks, separate adjudication and declaration templates.
- `data/assessment/`: extracted page text and masked PDFs. Embedded appendices are included; separate non-checklist and explicitly relevant external materials still need scope review.
- `evidence/`: BM25 candidate passages and reading aids. No label prediction or completeness guarantee is made. Retrieval uses no learned model or paid API.
- `results/`: real acquisition/preparation/EDA counts; human agreement only when reviewed paired labels exist. Runtime and peak process memory are measured for analysis. Preparation time is measured separately; downloading is not included in the offline timing.

The ten-paper pilot supports development checks. Prevalence estimates use the main sample, and H-focused development cases were selected on a declaration. Raw agreement and nominal Krippendorff alpha are calculated from original paired ratings; alpha stays undefined when labels lack variation. Small-pilot uncertainty and shared assistance must be disclosed. The [experiments README](experiments/README.md) describes the implemented classical and prompted LLM baselines and the planned evaluation on the same 50 held-out papers for L, D, E and H. Held-out scoring is pending.

## Data statement and release

Sources are public Anthology papers, official/archived venue guidance and the pinned ConfReady workbook. ACL material is generally CC BY 4.0 subject to item and third-party exceptions; source links and short excerpts are retained for guidance. ConfReady spreadsheet licence scope remains unresolved: it is an internal selection aid and must not be redistributed. See collection licensing notes and rubric source register.

Original papers contain public names, affiliations and contact information. Human records should retain only paper IDs, locators, short paraphrases and necessary evidence, without author profiles or rankings. Raters are coded A-D. Source PDFs, extracted texts, external workbooks and local dependency files are excluded by `.gitignore`; retaining a local research copy does not authorise publishing it. The annotation/rubric release licence requires team confirmation. Record actual hours and tools/purposes in the Phase 2 contribution and AI-use declarations.

## Remaining Phase 2 work

Complete human review and annotation, resolve or qualify historical requirements and reuse terms, freeze the revised rubric and RQ4 settings, fetch the 2026 checklist attachments into `data/declarations_eval/`, prepare the held-out masked cache and references, and complete the primary scoring analysis. Expand the EDA with human labels and prepare the rebuttal and revised literature tables. See `review_tracker.csv` and the [RQ4 experiment plan](experiments/README.md#rq4-experiment-plan). The mid-term video requirement is not implemented by this package. No external messages, repository submissions or publications have been made.
