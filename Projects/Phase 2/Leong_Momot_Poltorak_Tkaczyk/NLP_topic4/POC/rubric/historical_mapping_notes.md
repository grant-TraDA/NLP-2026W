# Historical mapping evidence and remaining qualifications

Prepared 12 November 2026 from AI source inspection; a team member has since confirmed all 28 mappings (`reviews/p2_review_KT.json`). `policy_register.csv` has **25 source-backed edition reference mappings, one unresolved mapping, and two partial matches**. This improves the initial register's 16 unresolved rows without replacing missing history with current ARR guidance.

## How the historical references were obtained

For each listed cutoff, GitHub's official `acl-org/aclrollingreview` repository history was queried for the most recent repository commit before that cutoff. Both `cfp.md` and `responsibleNLPresearch.md` were downloaded at the returned immutable commit. The local files, original URLs, full commits, commit dates and SHA-256 hashes are recorded in `archives/provenance.json`. These are historical reference versions; the repository commit date is not a claim that the particular file changed on that date.

| Reference edition | Cutoff used (UTC) | Returned commit prefix | Commit date |
|---|---|---|---|
| EACL 2023 | 21 October 2022 00:00 | 5fb6d1ddbb51 | 17 October 2022 |
| EACL 2024 | 16 October 2023 00:00 | 7daa982fc5c9 | 11 October 2023 |
| ACL 2024 | 16 February 2024 00:00 | ab779f3425c1 | 14 February 2024 |
| ACL 2025 | 16 February 2025 00:00 | 953cdaea999f | 14 February 2025 |
| EACL 2026 | 7 October 2025 00:00 | a38c16f69204 | 4 October 2025 |
| ACL 2026 | 6 January 2026 00:00 | f43a0bd47c59 | 5 January 2026 |

Cutoffs are reference dates around the listed submission cycles, not reconstructed per-paper deadlines. Earlier ARR cycles could also feed later conferences. Before making an individual policy-violation claim, confirm the relevant paper's submission/commitment route and applicable version, or retain the uncertainty. Source-backed reference wording alone does not establish that every reference-version detail was mandatory for every accepted paper.

## Edition inheritance and conflicts

- [ACL 2024](https://2024.aclweb.org/calls/main_conference_papers/), [ACL 2025](https://2025.aclweb.org/calls/main_conference_papers/) and [ACL 2026](https://2026.aclweb.org/calls/main_conference_papers/) explicitly incorporate ARR submission requirements. Their paired historical snapshots provide A1, B1, C2 and D1 wording. The archived calls establish the dedicated Limitations requirement at the reference cycles.
- [EACL 2024](https://2024.eacl.org/calls/papers/) uses ARR and independently mandates a dedicated Limitations section. Its contemporaneous ARR call only encouraged such a section. Use the stronger conference-specific rule for L-a; do not treat the ARR statement as overriding it. The archived instrument supplies the other question mappings.
- [EACL 2026](https://2026.eacl.org/calls/papers/) uses ARR and independently specifies a dedicated Limitations section. The October 2025 ARR reference supplies its relevant question wording; the selected paper's published instrument independently confirms the four question IDs.
- [EACL 2023](https://2023.eacl.org/calls/papers/) accepted both direct and ARR-reviewed submissions. Its official call provides a limitations mandate and related experimental/new-data review criteria, but that does not prove a universal B1/C2/D1 form across both routes. The contemporary ARR form exists; applying it to every direct EACL paper would be an unsupported inference.

## What remains unresolved

These three EACL 2023 mappings are route-dependent. ARR-reviewed papers answered the contemporaneous ARR checklist (B1, C2 and D1 at lines 49, 93 and 112 of the archived `EACL2023_responsibleNLPresearch.md`). Direct EACL submissions faced only the call's review criteria.

- **EACL2023_D:** no verified universal edition-specific B1 requirement/instrument covering both routes. Keep the source-credit observation as descriptive research coding.
- **EACL2023_E and EACL2023_H:** relevant review criteria exist, but the exact question and scope equivalence are partial. In particular, instructions for newly collected data do not establish the full scope of all human-participant studies. Keep the mapping qualifications in the report.
- **All mappings:** a team member reviewed every source and confirmed all 28 mappings without changing a status (`human_confirmed=YES`). Evidence links per mapping are in `reviews/p2_review_KT.json`.

## Published form availability is separate

`published_instrument_checks.csv` records only question presence for the two downloaded 2026 instruments. The [selected ACL 2026 form](https://aclanthology.org/attachments/2026.acl-long.2037.checklist.pdf) is reduced and omits B1; the [selected EACL 2026 form](https://aclanthology.org/attachments/2026.eacl-long.59.checklist.pdf) includes it. Do not infer a blank, No, or N/A response for a question that is not in the published form. The content audit can still code attribution, but the B1 declaration–evidence comparison is unavailable for that ACL paper. Do not infer that every paper in either edition necessarily uses the identical form.

## Archive handling

The downloaded ARR snapshots are local verification artifacts in `archives/`, checked against the SHA-256 values in `provenance.json`. `POC/.gitignore` keeps them out of Git; recreate them from the commit URLs in `provenance.json`. The `acl-org/aclrollingreview` repository is MIT-licensed. The main register stores links and paraphrases. The ACL 2023 and EACL 2023 edition pages have no frozen snapshot. This file does not assert a licence for the website text.
