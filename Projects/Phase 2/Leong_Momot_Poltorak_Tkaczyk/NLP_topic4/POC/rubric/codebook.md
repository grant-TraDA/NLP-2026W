# Evidence-based reporting pilot codebook

Version: **POC-0.1**, prepared 12 November 2026. Status: ready for human pilot review; not a frozen or human-validated codebook. Method source of truth: `Phase 1/test6.tex`, especially the requirement mapping and annotation protocol. No human annotation has been created by this document.

## What the judgment means

Assess whether a paper documents the selected reporting details within the agreed evidence scope. Do not judge scientific quality, factual correctness, ethical conduct, or whether experiments were actually reproducible. A complete author checklist is a declaration, never the reference answer. An incomplete content label is not automatically a policy violation: checklist completion and positive answers are different obligations, and a justified negative answer can be acceptable under the relevant policy.

Use `policy_register.csv` to identify the edition-specific mapping. `VERIFIED_EDITION_SOURCE` means the relevant official edition page and/or its incorporated historical ARR source was inspected by an AI assistant and a team member confirmed the mapping (`reviews/p2_review_KT.json`). Historical ARR references are commit-pinned, with dates and checksums in `archives/provenance.json`; see `historical_mapping_notes.md` for qualifications. `UNRESOLVED` means history or wording is not yet established. Do not apply the live ARR page retrospectively to fill historical gaps. Content observations under this research rubric may still be collected, but unresolved mappings cannot support a venue-compliance claim. A checklist observed on one paper establishes that instrument's wording, not universal coverage of its edition. Also consult `published_instrument_checks.csv`: historical reference wording and actual published question availability are separate fields.

## Before reading

1. Use your assigned paper and your own rater worksheet. Work without seeing the other rater's answers, AI-proposed labels, or author declarations.
2. Check the paper ID, codebook version, policy mapping and evidence scope. Inspect the masked PDF to ensure that declaration pages have been excluded and original PDF page numbering is recoverable.
3. Enumerate the relevant objects: existing datasets and pretrained models behind the main results; main experiments; and new human annotation or evaluation studies performed in this work. Save the list in the notes. Object-level notes support one final label per paper and criterion; objects are not independent observations.
4. Record a T1-only judgment first. Then extend the search to T2/T3 and record the final-scope judgment separately. Never overwrite the T1 record or the original independent rating.

## Evidence scope

| Tier | Included | Recording rule |
|---|---|---|
| T1 | Main paper text, with author declarations masked | PDF page, printed page if different, section, brief paraphrase |
| T2 | Appendices and Anthology-hosted supplements, excluding declarations | File name, PDF page and section |
| T3 | External materials explicitly linked by the paper for the detail being assessed | URL, retrieval date, version/commit where available, file/path/line or page |

A repository linked generally is not automatically evidence for every missing detail. Inspect relevant explicitly pointed-to documentation; record the search and any download/version limits. Do not search indefinitely for an unmentioned protocol. Keep evidence short; prefer paraphrases and at most two quoted sentences per evidence item. Do not copy names, email addresses, or unrelated personal details into records.

An unavailable, decisive referenced supplement produces `UNCLEAR`, with its URL and missing-material reason. It does not prove `ABSENT`. If sufficient positive evidence is already present, an unrelated unavailable file need not prevent a label. Extraction failures require PDF inspection or `UNCLEAR`, never a keyword-based absence claim.

## Criterion rules

### L: limitations (ACL 2023 question A1)

Applies to every paper. Assess **L-a**, a dedicated Limitations section where the historical edition requires one, and **L-b**, at least one limitation specific to the paper's method, data, evaluation or scope. A bare heading, generic disclaimer, future-work wish, or generic statement that all models have limitations does not satisfy L-b. A concrete restricted language/domain/data scope can qualify if it identifies a limitation of this work. Record **L-x**, a consequence for interpreting claims, separately as descriptive; it does not increase the required-detail denominator.

Complete requires every applicable required detail. A dedicated heading with only generic future work is partial. A substantive limitation without a required dedicated section is partial. If neither is present after the full search, use absent. Unknown historical section requirements must be recorded as unresolved rather than silently assumed.

### D: attribution of central artifact sources (ACL 2023 question B1)

Enumerate every existing dataset and pretrained model behind the main results. **D-a** requires identifiable attribution for each such dataset; **D-b** for each such model. A citation or unambiguous named release identifies the source, with a reference entry or release pointer that can be checked. A generic word such as Transformer does not identify a particular pretrained model. Reused baselines relevant to the main comparison belong in the object list. Do not expand this bounded research check into a complete audit of every library, tool or all aspects of B1.

Complete requires all in-scope objects to be attributed; partial means some objects are attributed or identification is incomplete; absent means none is adequately attributed after searching. If there are no reused central datasets or pretrained models, use not applicable. A newly created dataset's collection-source description can be noted descriptively but does not substitute for attribution of an existing dataset used elsewhere in the work.

### E: experimental setup (ACL 2023 question C2)

Enumerate the main experiments. For each, assess **E-a**, the data split and training/inference procedure; **E-b**, the search procedure or an explicit statement that no search occurred; and **E-c**, final hyperparameter or decoding settings needed to interpret that experiment. Use method-appropriate settings: do not require a learning rate for an inference-only model. For inference-only LLM work, record prompts/templates and decoding configuration where relevant. A fixed default must identify the implementation/model version and specify the setting/default being used sufficiently clearly to locate it. Do not infer that no search occurred merely because none is described.

Complete requires every detail for every main experiment. Partial means at least one required aspect is supported but others are missing/incomplete. Absent means none is supported. Use not applicable only when the paper reports no computational experiments. If an experiment's identity or a decisive supplement is inaccessible, use unclear. E-a is this project's operationalisation, not automatically the exact wording of C2 in every edition; keep policy-mapping qualifiers.

### H: participant instructions (ACL 2023 question D1)

Applies to new human annotation/evaluation or participant studies performed for this work, including the paper's authors performing annotation or evaluation. A purely automated model/LLM judge is not a human. Merely reusing a dataset whose earlier creators used annotators does not make this paper's H applicable.

For every in-scope study, **H-a** requires the full participant-facing instruction text, task prompts, or an archived linked instrument that supplies it. A description of the task is not the same as the full instructions. Complete requires full instructions for every study. Partial includes a summary, a partial script, or full instructions for only some studies. Absent requires establishing that the study applies and searching all available agreed tiers without finding even partial instructions. If the paper does not establish whether new humans were used, use unclear, not not applicable. If a linked instruction file cannot be retrieved, use unclear when it is decisive.

Record **H-x**, screenshots, and **H-y**, risk disclaimers, as descriptive fields in the bounded Phase-1 rubric. Because the original D1 wording mentions these examples, this pilot does not claim to exhaust every aspect of D1; explain the narrowed operationalisation in the report.

## Labels and detail flags

| Label | Decision |
|---|---|
| COMPLETE | Applies; every required applicable detail is supported for every in-scope object |
| PARTIAL | Applies; some required content is supported, but at least one detail/object is missing or incomplete |
| ABSENT | Applies; no required content is supported after a documented search of all available agreed tiers |
| UNCLEAR | Applicability, interpretation, mapping needed for the label, or decisive evidence access cannot be resolved |
| NOT_APPLICABLE | Affirmative content-based reason that the criterion does not apply |

Detail flags use `PRESENT`, `PARTIAL`, `MISSING`, `UNCLEAR`, or `NOT_APPLICABLE`, for example `E-a=PRESENT;E-b=MISSING;E-c=PARTIAL`. Use `PARTIAL` for an incomplete detail or incomplete object coverage. Do not encode every uncertainty as missing. Keep descriptive flags separate. All nonblank labels require a human-readable rationale; complete/partial labels require a locator, absent requires a search log, and not-applicable requires an applicability explanation.

## Adjudication and declaration reveal

After both independent copies are submitted, calculate raw agreement from those copies and inspect disagreements. A third member who rated neither copy records the adjudicated label, reasons, and evidence; both original copies remain unchanged. If a codebook change affects previous cases, increment the version and re-rate affected cases. The first two papers are development material; all ten pilot papers stay outside the later held-out evaluation set.

Only after the evidence judgments are final should the coordinator join the declaration table. Store question presence, raw response, normalised answer (`YES`, `NO`, `NOT_APPLICABLE`, `BLANK`, `UNAVAILABLE`, `OTHER`) and explanation separately. A question absent from a reduced form is unavailable/not asked, not a blank or a negative answer. A blank field does not establish inapplicability. Supported/partly supported/unsupported Yes outcomes derive from complete/partial/absent content judgments; unclear cases stay unresolved. Assess justified No responses against the actual policy and retain the reason.

## AI assistance and human confirmation

The user authorised AI help. AI may extract text and propose evidence candidates, but output remains `AI_SUGGESTION` until a person checks the cited source. AI cannot sign a human rater ID or create a human agreement score. For the independent-human mode, do not expose model-generated content labels or shared evidence suggestions before initial ratings; use raw text search and PDF navigation. If evidence suggestions are shared before rating, record `AI_ASSISTED_EVIDENCE`; if proposed labels are shown, record `AI_ASSISTED_LABEL`. Analyse/disclose these modes separately, and do not describe them as unassisted independent human coding.

Each completed human rating must record who confirmed it, the confirmation date, actual time and assistance mode/tool/purpose. Never present AI confidence as human agreement. The tiny pilot can test the process and expose ambiguities; its agreement estimates are not proof of codebook reliability. Report raw counts and denominators; undefined agreement coefficients remain undefined with a reason.

## Immediate team review

Confirm POC-0.1 before the first two ratings, especially the bounded scope of D, the per-method E settings, the H self-annotation rule, and the treatment of missing linked evidence. Human-review the source register. POC-0.1 is a proposal that makes these choices explicit; it does not assert that the team has already agreed to them. Record any departures from `test6.tex` in the POC README/report and rebuttal.
