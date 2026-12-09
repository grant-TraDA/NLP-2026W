POC DEVELOPMENT-SAMPLE COLLECTION

Run from the project root: python POC/collection/collect.py
Install POC/requirements.txt and Poppler (pdftotext). Docling checks
body length and PyMuPDF reads the printed D1 checkbox glyph. Network retrieval may require the execution
environment's network approval. Existing cached source files are reused.

The sample implements Phase 1/test6.tex: one first-eligible development
paper from each of seven official main-proceedings strata, ordered by
SHA-256 of UTF-8 "42|AnthologyID", plus three distinct H-development
papers from the pinned ConfReady ACL2023 Main-long D1-Yes frame. Full
source-frame CSVs and XML snapshots are retained. The 2023 EACL mixed
volume is screened using body length before References, not total PDF
length. The selected rank-1 paper has nine complete pages before its
References heading on PDF page 10 and satisfies the greater-than-five
page rule. No replacement was needed in this snapshot.

Source snapshots come from the official acl-org/acl-anthology repository
and official ACL Anthology paper/attachment endpoints. The source XML
URLs track master; local bytes are pinned by acquisition_checksums.csv.
The source pages and PDFs are cached and not silently refreshed on rerun.
The three supplementary candidates have printed D1 checkbox evidence
saved separately under data/declarations. Extraction detects a checked
glyph; a human visual confirmation remains a sampling-freeze task.

All ten papers are DEVELOPMENT data. This is not the 40-paper main
evaluation sample. The H-focused subset is selected on author declaration
and cannot support unweighted prevalence estimates of reporting quality.
The sampling frame describes declaration states, not compliance labels.

Original PDFs remain UNMASKED under data/originals. They must not be given
to blind raters. Parent integration creates masked assessment copies.
Separate checklists and D1 verification audit files are declaration-only
and stay outside annotation inputs until human judgments are final.

Rights: ACL material is generally CC BY 4.0 for these years, subject to
item-level and third-party exceptions. Preserve attribution and source
links. The ConfReady workbook is stored under external_internal_only:
repository AGPL-3.0 coverage of the spreadsheet is unclear; do not
redistribute it as a cleared dataset. It was parsed without executing
ConfReady repository code. No licence inference is made for externally
linked artifacts, which are not automatically downloaded here.

Limitations: this acquisition retrieves Anthology-hosted attachments,
not every externally linked repository or instrument mentioned in a paper.
Checklist absence from landing-page links means embedded-or-unavailable
review pending, not confirmed absence. Final masking/checklist discovery
and policy applicability checks are recorded by the integration workflow.
No human annotations or compliance conclusions are generated here.

HELD-OUT SAMPLE (collect_main.py)

Run from the project root: python POC/collection/collect_main.py [--fetch] [--write]
Default is a dry run (no network, nothing written). Requires pypdf.

Draws the 40 main and 10 supplement papers from the same pinned frames.
Steps: verify frame checksums (CRLF-normalised) -> reproduce the ten
development papers from an empty registry and stop on any mismatch ->
main (next eligible ranks per stratum) -> supplement (D1-Yes frame).
Any paper already assigned to an earlier role is skipped and the next
rank is taken (e.g. 2023.acl-long.489 is ACL 2023 rank 3 and H-development).
--fetch downloads only PDFs needed for a decision (EACL 2023 body length,
printed D1 checkbox), 1 s apart, from aclanthology.org.
--write freezes data/manifest_eval.csv and data/frames/eval_selection_log.csv
and refuses to overwrite a manifest listing a different sample.
Held-out D1 verifications are written to data/declarations_eval/.
