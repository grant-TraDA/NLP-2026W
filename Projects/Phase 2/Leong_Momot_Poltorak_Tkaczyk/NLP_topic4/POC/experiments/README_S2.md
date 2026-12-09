# S2 · Full-text LLM baseline

S2 sends one English reporting question and the full extracted text of a prepared article to a local language model. It makes a separate request for each paper and criterion and records a single label per request. With the default criteria, each article produces four independent requests.

| Entry point | What it runs |
| --- | --- |
| [`S2_prompt_from_pdf.ipynb`](notebooks/S2_prompt_from_pdf.ipynb) | Main PDF inspection notebook. Uses Docling and source-verified spacing recovery to build the S2 prompt locally. Includes setup for the Docling kernel and the extraction comparisons. |
| [`S2_luna_evidence_batch.ipynb`](notebooks/S2_luna_evidence_batch.ipynb) | OpenAI Batch variant with a label and page-checked quotations. Uses all articles in the pilot manifest, four criteria, and five temperatures by default. |
| [`run.py --method s2`](run.py) | The single-call baseline over pages in PDF order. |
| [`s2_repeats.py`](s2_repeats.py) | The same prompt with several seeds. It can compare page orders or run synthetic controls. |
| [`score.py`](score.py) | Offline evaluation of exported labels against a reference JSONL file. |
| [`S2_seeded_experiments.ipynb`](notebooks/S2_seeded_experiments.ipynb) | Jupyter interface for the repeats runner. The default `RUN_LIVE = False` loads saved results. Enabling it launches `s2_repeats.py` with the parameters in the notebook's last code cell. |

The [archived pypdf notebook](notebooks/archive/S2_prompt_from_pdf_pypdf.ipynb) preserves the previous extraction procedure. The CLI runners read prepared page caches.

## What goes into S2

1. **Prepare the PDF.** [`prepare_documents.py`](../scripts/prepare_documents.py) detects checklist pages and continuations with PyMuPDF. It blanks those pages in `assessment.pdf`, extracts the remaining text with Docling and Poppler spacing recovery, and records the mask in `pages.json`. This is a page-level heuristic. A page selected for masking disappears from the prompt in full.
2. **Select articles.** [`document.py`](document.py) loads [`POC/data/manifest.csv`](../data/manifest.csv) by default. Each row needs a unique `paper_id` and a `sample_role`. The CLIs accept an alternate `--manifest` and filter by repeated `--role` and `--paper-id` values. The loader restricts known pilot IDs to development roles.
3. **Read the page cache.** The default path is `POC/data/assessment/<paper_id>/pages.json`. `--cache-root` changes the default directory. An optional `pages_file` column overrides the cache path for a row and resolves relative paths against the manifest directory. `read_pages()` checks that the records are in one-based PDF page order and have a Boolean `checklist_masked` flag and string `text`. It filters masked pages, requires some usable text, and takes the SHA-256 of the entire cache file before filtering. The runners reject duplicate cache digests across selected papers.
4. **Build the context.** `full_document()` joins the remaining pages with blank lines, using `[PDF page N]` before the extracted text of each page. Embedded appendices enter the prompt as part of the PDF. The scope is `masked_pdf_with_embedded_appendices`. The model's document input consists entirely of extracted text, so any visual material is represented by whatever text extraction retained. Separate attachments and linked material are outside this scope.

```mermaid
flowchart TB
    pdf["Source PDF"] --> prep["Extract text and detect checklist pages"]
    prep --> cache["pages.json"]
    manifest["Manifest and CLI filters"] --> read["Select papers and load their caches"]
    cache --> read
    read --> context["Keep unmasked pages with original PDF page numbers"]
    questions["One question from rules.py"] --> prompt["Question + label instruction + full page text"]
    context --> prompt
    prompt --> server["Local Chat Completions server"]
    server --> validate["Validate JSON and label"]
    validate --> result["papers/ID.json · llm.plain"]

    classDef source fill:#E8F0FE,stroke:#3762A3,color:#172B4D
    classDef step fill:#EDF3F8,stroke:#59738D,color:#142B3D
    classDef output fill:#E4F4ED,stroke:#34785E,color:#113F30
    class pdf,cache,manifest,questions source
    class prep,read,context,prompt,server,validate step
    class result output
```

## Prompt and label contract

The questions come from [`rules.py` → `QUESTIONS`](rules.py#L6). S2 uses these reporting questions while S1 uses the detail definitions and rules in that module.

| Criterion | Question sent to the model |
| --- | --- |
| L · Limitations | Did the paper describe the limitations of its work? |
| D · Artifact attribution | Did the paper cite the creators of the artifacts it used? |
| E · Experimental setup | Did the paper discuss the experimental setup, including hyperparameter search and the best-found values? |
| H · Participant instructions | Did the paper report the full text of the instructions given to participants? |

[`llm.py` → `plain_prompt()`](llm.py#L21) builds a single user message. The example uses the L question and a short stand-in for the actual extracted pages.

```text
Did the paper describe the limitations of its work?
Return a JSON object with a "label" field set to one of: COMPLETE, PARTIAL, ABSENT, UNCLEAR, NOT_APPLICABLE.

<PAPER>
[PDF page 1]
…

[PDF page 2]
…
</PAPER>
```

The payload consists of this user message and the decoding settings. The model interprets the five labels directly from the question and instruction. Criterion details, rubric definitions, examples, passage rankings, and citation requirements are outside the prompt. S2 by itself skips passage construction and ranking. A combined run can compute passages for the other selected methods.

The client uses `choices[0].message.content`. `validate_answer(raw, None)` accepts a JSON object with a case-sensitive `label` from the five values above and retains that field only. Any extra keys in the model's JSON are discarded. The single-call baseline expects bare JSON. The repeats runner also unwraps a single Markdown code fence around the entire response, with or without a `json` marker. Both treat `finish_reason: "length"` as an error before validating the content.

## Single-call baseline

[`run.py` → `llm_results()`](run.py#L40) builds the full text once per paper, then calls `LocalLLM.classify()` once per criterion, sequentially. The endpoint must be a local HTTP URL with host `127.0.0.1`, `localhost`, or `::1`. The client sends the full prompt and leaves context handling to the server. The server's context needs to fit the complete rendered prompt and the output budget.

| Setting | Effective behavior in `run.py --method s2` |
| --- | --- |
| Model | The caller supplies the server's model identifier with `--llm-model`. |
| Temperature | Always `0` in the request from `LocalLLM.classify()`. |
| Seed | Omitted from the request. |
| Output budget | `--llm-max-tokens`, default `384`, sent as `max_tokens`. |
| Request timeout | `180` seconds, the default in `LocalLLM.complete()`. |
| Context preflight | Available in paired rubric mode, which excludes S2. |

**CLI detail.** `--llm-temperature`, `--llm-seed`, `--llm-timeout`, and `--llm-runtime` are wired to the paired rubric path. For explicit control over seed, temperature, and timeout in S2, use the repeats runner.

Run from `NLP_topic4/POC/experiments` with Python 3.11+ and a running local model server. Replace `MODEL_ID` with its configured model name and choose a fresh output directory.

```bash
llm_url=http://127.0.0.1:8080/v1/chat/completions
llm_model=MODEL_ID
python3 run.py --method s2 --llm-url "$llm_url" --llm-model "$llm_model" \
  --paper-id 2024.eacl-long.27 --criterion L --output runs/s2-one-paper
```

Omit `--criterion` to run L, D, E, and H. Omit `--paper-id` to run every paper selected by the manifest and role filters. Use `--method s2` for S2 alone. A configured endpoint with no explicit `--method` adds S2 to the default S1 and S3-BM25 selection.

| Output | What to inspect |
| --- | --- |
| `papers/<paper_id>.json` | `llm.plain.<criterion>` contains `status: "ok"` and the model label, or `status: "error"` and an error message. Each entry has prompt character count and elapsed time. Successful replies can also include server-reported prompt and completion token counts. The paper record includes the scope and page-cache digest. |
| `summary.json` | Selected methods, criteria and papers, manifest and source hashes, model settings, paper-level input failures, and status counts under `llm_attempts.plain`. |

A failed request becomes a single error entry and the runner continues with the remaining criteria. A cache or paper-processing failure goes into `input_failures` and skips that paper's export. The script writes the outputs and exits with status 1 when either kind of failure occurred. The baseline keeps parsed results and diagnostics. The repeats runner keeps request templates and response text for inspection.

## Seeded repetitions and controls

[`s2_repeats.py`](s2_repeats.py) uses the same `plain_prompt()` as the baseline. Its defaults are seeds `11, 22, 33, 44, 55`, temperature `0.2`, a `384`-token output cap, and a `600`-second timeout per request. Override these with repeated `--seed` values (at least three distinct seeds), `--temperature`, `--llm-max-tokens`, and `--request-timeout`. Each attempt sends its seed to the server. Reproducibility depends on how that server and model handle seeded decoding.

| Suite | Cases and conditions |
| --- | --- |
| `real` | One case per selected paper and criterion. `original` keeps PDF order. `reversed` reverses page order with page text and original page numbers intact. `--original-only` skips the reversed condition. |
| `controlled` | Synthetic L and E cases. The decisive sentence goes first or last, or a neutral sentence replaces it at the end. The fixtures expect `COMPLETE` when the decisive sentence is present, `ABSENT` for L without it, and `PARTIAL` for E without it. |
| `position` | One synthetic L case with the same limitation at the beginning, middle, or end of 32 fixed background paragraphs. All three conditions expect `COMPLETE`. |
| `both` (default) | Runs `controlled` and `real` in the same experiment. |

The runner reuses the same seeds across conditions and compares adjacent conditions in their defined order. It counts changed labels only when both replies for that seed are valid. Reversing pages changes both where evidence appears and the reading order. The dedicated position suite moves one passage while preserving the order of the background paragraphs. Agreement across seeds measures stability. Controlled expectations and human references are the inputs for measuring correctness.

For each real paper and criterion, the export uses votes from the **original** condition. Only valid replies cast a vote. A label needs **more than half of all planned draws**. With five seeds, `PARTIAL, PARTIAL, ABSENT, error, error` therefore exports `UNCLEAR` with status `abstained`. A majority for the label `UNCLEAR` itself exports with status `ok`.

```mermaid
flowchart TB
    attempts["Logged attempts for one original-order case"] --> majority{"One label has more than half of all planned draws?"}
    majority -->|"Yes"| label["status = ok<br/>label = majority label"]
    majority -->|"No"| valid{"At least one valid reply?"}
    valid -->|"Yes"| abstain["status = abstained<br/>label = UNCLEAR"]
    valid -->|"No"| error["status = error<br/>Missing prediction"]

    classDef source fill:#E8F0FE,stroke:#3762A3,color:#172B4D
    classDef step fill:#EDF3F8,stroke:#59738D,color:#142B3D
    classDef output fill:#E4F4ED,stroke:#34785E,color:#113F30
    classDef attention fill:#FFF1DE,stroke:#9C641E,color:#573609
    class attempts source
    class majority,valid step
    class label output
    class abstain,error attention
```

Run with the same `llm_url` and `llm_model` shell variables. Replace the `--runtime` value with the server build, model revision or digest, quantisation, and context size. This string is saved as metadata.

```bash
python3 s2_repeats.py --suite real --original-only \
  --paper-id 2024.eacl-long.27 --criterion L \
  --llm-url "$llm_url" --llm-model "$llm_model" \
  --runtime "SERVER_BUILD MODEL_REVISION QUANTISATION CONTEXT" \
  --output runs/s2-seeded-one-paper
```

This makes five requests. Removing `--original-only` makes ten. More generally, the number of requests is the number of seeds times the total number of case–condition combinations. For instance, ten papers and four criteria in original order take 200 requests at five seeds.

| File in the run directory | Contents |
| --- | --- |
| `config.json` | Model and runtime settings, seeds, source hashes, cache digests for real cases, and hashes of request templates. |
| `requests.json` | One request template per case, criterion, and condition. The runner adds a seed to each outgoing request. The templates include full input text. |
| `attempts.jsonl` | One row per case, criterion, condition, and seed, with status, elapsed time, and available response text, format, finish reason, and token counts. |
| `summary.json` | Vote counts, valid and failed attempts, unanimous decisions, majority availability, matched-seed comparisons, and controlled-case agreement with expected labels. |
| `papers/<paper_id>.json` | Classifier-compatible export under `llm.plain.<criterion>`, with original-order votes and the aggregate decision. Synthetic cases appear only in the experiment logs and summary. |

To resume, repeat the command with `--resume` and the same output directory. The runner rebuilds and checks the configuration before making calls. Every logged attempt counts as done, including errors. A fresh output directory is required to rerun failed attempts. The command exits with status 1 if any attempt in the completed log failed.

## Scoring against human references

[`score.py`](score.py) reads the paper exports and a frozen reference JSONL with one row per adjudicated paper and criterion. The required fields are `paper_id`, `criterion`, `label`, `scope`, and `pages_sha256`. The scope and digest must match the run. The file hash ties the reference to the exact prepared text.

```bash
python3 score.py --run runs/s2-seeded-one-paper --references path/to/references.jsonl
```

For a seeded run the default input is the original-order aggregate label from the paper export. Add `--s2-seed 11` to use the original-order attempt for seed 11 instead. The scorer excludes human `UNCLEAR` labels from classification and counts them separately. It records missing model labels as `NO_PREDICTION` and reports decision coverage, accuracy at coverage, macro-F1 over reference-supported labels, per-class scores, and confusion counts by sample role and criterion. Coverage counts predictions other than `UNCLEAR` and `NO_PREDICTION`. S2 supplies only a label, so its score has no retrieval or citation metrics.

## Verification

`python3 check.py` passed the repository's controlled checks. A separate local test server exercised both S2 entry points using a prepared paper. It verified the outgoing prompt and decoding fields, strict and fenced JSON handling, length-limit errors, matched-seed comparisons, abstention, and resume. The scorer was checked with a synthetic reference for both the aggregate and an individual seed. These checks cover request construction and result handling. Measuring model accuracy requires a model run and adjudicated references.
