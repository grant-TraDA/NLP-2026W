# Question set format

The pipeline reads `data/questions/questions.json`. This file is the contract between
the annotation work and the code: if an item validates, the pipeline can run it.

Validate at any time with:

```sh
    python -m src.questions
```

## File shape

```json
{
  "schema_version": "1.0",
  "corpus": {
    "topic": "<the one authorised NLP topic>",
    "files": ["01_intro.pdf", "02_embeddings.pdf"]
  },
  "items": [ ...item objects... ]
}
```

## Item object

| Field            | Required | Meaning                                                                     |
| ---------------- | -------- | --------------------------------------------------------------------------- |
| `id`             | yes      | Stable identifier, e.g. `q001`. Never reused or renumbered.                 |
| `question`       | yes      | The question as a student would ask it.                                     |
| `answerability`  | yes      | `answerable`, `partial` or `unanswerable` (gold label, after adjudication). |
| `answer_points`  | yes      | List of the facts a correct answer must state. Empty for `unanswerable`.    |
| `spans`          | yes      | Evidence in the corpus. Empty for `unanswerable`.                           |
| `split`          | yes      | `validation` (threshold tuning) or `test` (never used for tuning).          |
| `annotations`    | yes      | One entry per annotator, kept so agreement can be computed.                 |
| `adjudicated_by` | no       | Who resolved a disagreement; `null` if the annotators agreed.               |
| `notes`          | no       | Free text, e.g. why an item is hard.                                        |

`split` is currently empty for all questions, as of 2025-12-01 all experiments
used a random split.

### `answer_points`

```json
{"point_id": "p1", "text": "BM25 scores terms by frequency and inverse document frequency", "supported": true}
```

`supported` says whether the corpus contains evidence for that point. This is what
makes `partial` items scorable: a `partial` item has at least one supported point and
at least one unsupported one, so a gated answer can be judged on whether it covers the
supported points *and* flags the missing one.

### `spans`

```json
{"doc_name": "02_embeddings.pdf", "page": 4, "quote": "verbatim text copied from the page"}
```

The **quote is authoritative** — copy the wording exactly from the page. Line breaks and
repeated spaces do not matter: the validator collapses all whitespace on both sides
before matching, so a sentence that wraps across two lines in the PDF can be pasted as
one line. Keep a quote long enough to occur only once on its page; the validator reports
it if it does not. The validator stores no character offsets.

## Counts the validator expects

Topic card: 120 items — 60 `answerable`, 30 `partial`, 30 `unanswerable`; split 40
validation / 80 test, stratified so each split holds the same class proportions.
Documented fallback: 60 items with binary answerability. Wrong counts are reported as
warnings, not errors, so an incomplete file still validates while annotation is in
progress.

## Rules the validator enforces as errors

- `id` unique; `split` and `answerability` from the allowed values.
- `answerable`: at least one span and at least one supported point.
- `partial`: at least one supported and at least one unsupported point, at least one span.
- `unanswerable`: no spans and no supported points.
- Every span resolves in the loaded corpus: the file is present, the page exists, and the
  quote occurs on that page exactly once.
- At least two annotators per item once the item is final; `adjudicated_by` required where
  the annotators disagree on `answerability`.
