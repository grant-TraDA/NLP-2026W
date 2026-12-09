# Automated reporting experiments

Run these notebooks with a Python 3.11+ kernel. Start with the [data preparation commands](#running-and-scoring-the-held-out-comparison) for live runs. The S2 and S4 notebooks start in replay mode.

S1 and S2 provide the two baseline classes for RQ4: classical rules and a prompted LLM. S3 and S4 are prompted LLM comparison conditions. S3-Hybrid uses a pretrained MiniLM encoder for ranking; the LLM still assigns the label.

| Method | Input and output | Walkthrough |
|---|---|---|
| **S1** | Uses section boundaries and local lexical patterns. Adapted L-b uses dependency parsing and intellectual attribution via spaCy 3.8.7 and `en_core_web_sm` 3.8.0. It retains detail statuses, rule reasons, hit counts, and locators. Only L can receive criterion-level `COMPLETE` or `PARTIAL`. D and E return `UNCLEAR`. H can return `NOT_APPLICABLE` when an explicit statement establishes inapplicability and `UNCLEAR` otherwise. | [Rules and pilot hits](notebooks/S1_rule_based.ipynb) · [L-b attribution](LB_ATTRIBUTION.md) · [Earlier evidence checks](notebooks/S1_evidence_evaluation.ipynb) |
| **S2** | One generic question per criterion over the full extracted text from the masked PDF, in page order. Returns a label. The standard local runner uses temperature `0`, up to `384` output tokens, and omits the seed. | [S2 guide](README_S2.md) · [Docling prompt](notebooks/S2_prompt_from_pdf.ipynb) · [Luna Batch](notebooks/S2_luna_evidence_batch.ipynb) · [Seeded S2](notebooks/S2_seeded_experiments.ipynb) · [Recorded results](results/s2-seeded-qwen-pilot.json) |
| **S3-BM25 / S3-Hybrid** | Retrieves up to three passages per reporting detail and applies a shared rubric. BM25 uses `k1=1.5`, `b=0.75`, windows of up to 90 words and a 70-word stride by default. Ranking excludes blocks identified as bibliography text. Returns a label and evidence IDs. The primary RQ4 run uses the same model and standard local decoding as S2. The hybrid combines BM25 and MiniLM ranks with reciprocal rank fusion. | [Grounded decisions](notebooks/S3_evidence_grounded.ipynb) · [Model comparison](notebooks/S3_model_comparison.ipynb) |
| **S4** | The same rubric and evidence-ID format run over all passages in document order. The paired profile matches the S3 instructions and changes the passage selection. | [Full paper with a rubric](notebooks/S4_full_paper_rubric.ipynb) · [Recorded results](results/s4-qwen-pilot.json) |

See the [current status](STATUS.md) for pilot findings and the [OpenSpec methodology review](../../openspec/changes/pilot-automated-experiments/methodology-review.md) for earlier design decisions.

For the current L-b pipeline, start with the [S1 notebook](notebooks/S1_rule_based.ipynb). It includes the sentence audit and the diagnostic entity registry. The [S1 evaluation history](evaluation/s1/README.md) records the verified pilot results and how to reproduce them.

BM25 is a credible baseline. BEIR found it robust across zero-shot retrieval tasks. The hybrid gives paraphrases a second route into the candidate set, and the lexical comparison tests whether that adds value for this corpus. DAPR motivates supplying document context to passages, so this pilot includes section titles in both ranking inputs. ConfReady provides a checklist-specific precedent for structure-aware retrieval and fusion. Its checklist response score and this project's evidence-based labels address different outcomes. The dense model is a public sentence encoder used without task-specific fine-tuning. [BEIR](https://arxiv.org/abs/2104.08663) · [DAPR](https://aclanthology.org/2024.acl-long.236/) · [ConfReady](https://aclanthology.org/2025.emnlp-demos.49.pdf) · [RRF](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) · [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Shared document analysis for S1

The preparation script masks checklist pages with PyMuPDF, then extracts page text with Docling and source-verified spacing recovery using Poppler. `read_pages()` validates the cache and retains the original PDF page numbers. RQ4 uses the masked PDF and its embedded appendices as the evidence scope. Use the rating protocol in the Phase 2 report when preparing references. [PoC preparation](../scripts/prepare_documents.py) · [Page cache reader](document.py) · [Phase 2 report](../../report/phase2.tex)

`run.analyze()` creates one `DocumentAnalysis` per S1 paper and passes it to `classical_document()`. The rules for L-a, D, E, and H consume the existing 90-word windows. L-b consumes the shared parsed sections through `recognize()`. The runner loads the parser once and keeps L-b's spaCy configuration and paragraph batching. The analysis caches the resulting sentence spans and registry export for the lifetime of the paper. Legacy S1 works with the passage view alone. [Runner](run.py) · [Shared analysis](document_analysis.py) · [Rule entry points](rules.py) · [L-b](limitations.py)

```python
from document import read_pages
from document_analysis import DocumentAnalysis, load_parser
from rules import classical_document

pages, _ = read_pages(cache_path)
document = DocumentAnalysis(paper_id, pages, load_parser())
result = classical_document(document)
by_passage = {passage.passage_id: passage for passage in document.passages}

for hit in result["details"]["D-a"]["evidence"]:
    for row in document.sentences_for(by_passage[hit["passage_id"]]):
        previous, following = document.neighbors(row.sentence_id)
        paragraph = document.paragraph(row.paragraph_id)
        print(row.raw_text, row.pdf_spans())
```

- `document.pages` contains the unmasked source text. `document.blocks` includes the headings recognized by L-b. `document.parsed_sections` retains section order and block type. Section names are heuristic and can repeat. The extraction provides no section hierarchy. `Front matter` is the fallback before a recognized heading.
- `Sentence.raw_text` retains the source characters within the existing sentence locator, including numeric citations. `Sentence.parse_text` comes from the same interval in the spaCy paragraph. Whitespace normalization, numeric citation masking, and the author–year punctuation adjustment preserve character count. Subtract `Sentence.parse_start` from `Token.idx` to get an offset in either sentence view. `pdf_spans(start, end)` maps the half-open interval to offsets in the extracted text on the original pages. Artificial spaces between blocks have no page coordinates. Material outside a sentence boundary stays available in the original pages and blocks.
- `neighbors()` follows the order of available sentences across passages and pages. Compare paragraph IDs and source spans before interpreting a neighbor as continuous context. `sentences_for()` matches by PDF interval overlap, so a sentence may occur in multiple lookups for overlapping windows.
- `document.entity_registry` caches the existing registry export with entities, mentions, rule IDs, roles, and locators. It retains all registry mentions and excludes bibliography blocks as before. The limit on displayed rule evidence is applied later by `summarize_details()`. The registry's names and roles are heuristic. [Entity registry](entities.py)
- Use `Sentence.span` for spaCy roots, dependencies, lemmas, and syntactic signals such as `neg` and modal auxiliaries tagged `MD`. `arguments()`, `phrase()`, and `discourse_agent()` are available for local arguments, noun phrases, and agents. L-b interprets future work, adverse effects, and ownership of limitations within its own rules. [Attribution helpers](attribution.py)

The next stages are methodological fact extraction and statement-scope resolution, a shared artifact inventory and source linking for D-a/D-b, a shared experiment inventory for E-a–E-c, study and instruction matching for H-a, and finally evidence aggregation, evaluation, and ablations. The current PDF text cache supplies page and character offsets. Table layout, full reference linking, and document-wide coreference are outside stage 1.

### Stage 1 regression checks

Run from the project root using an environment with `POC/experiments/requirements-lb.txt` installed.

```bash
python3 -B -m unittest discover -s POC/experiments -v
python3 -B POC/experiments/check.py
python3 -B POC/experiments/run.py --method s1 --cache-root POC/data/assessment-pypdf \
  --output POC/experiments/runs/stage1-nlp-after
```

The same runner command used `POC/experiments/runs/stage1-nlp-before` before the refactor. Use fresh output directory names for new runs. `snapshot()` and `validate_inputs()` in the history utility can compare the `papers` payloads and verify their frozen page digests. Both runs matched the archived stage 08 for all ten articles, including 6,139 sentence records, 16 positive L-b predictions, the registry, and the S1 details and evidence locators. Stage 08 is the baseline for that refactor on the pypdf cache. For the default Docling cache, see stage 09. [History utility](evaluation/s1/history.py) · [Archived baseline](evaluation/s1/archives/08-entity-registry.json.gz)

## Methodological facts and statement scope

Stage 2 reuses the shared spaCy parse, entity registry, and PDF locators. The extractor reads grammatical arguments and agents through `attribution.arguments()`, `phrase()`, and `discourse_agent()`. It keeps negation, modality, and scope as separate fields. Adapted S1 can export the candidates for inspection while keeping its criterion decisions and evidence unchanged. [Extractor](methodology.py) · [Shared analysis](document_analysis.py) · [Runner](run.py)

```bash
python3 -B POC/experiments/run.py --method s1 --inspect-facts --output POC/experiments/runs/stage2-facts
python3 -B -m unittest discover -s POC/experiments -v
python3 -B POC/experiments/check.py
```

In Python, access `document.methodology_facts` after constructing a `DocumentAnalysis` with spaCy. In the runner, the same candidates appear in the top-level `methodology_facts` field. A fact records its action, predicate, grammatical arguments and available registry IDs, actor and voice, polarity, modality, scope, rule IDs, and evidence. `evidence_ids` refer to entries in `s1.sentences`. The predicate and argument locators point to the original page text. The fact's `spans` cover its source sentence.

Scope records distinguish explicit local targets, explicit groups, explicit document-level declarations, and unresolved cases. A local qualifier takes precedence over a study-wide frame in the same statement. A demonstrative can use a unique target in the preceding sentence, with one additional sentence of lookback within the same paragraph when the preceding sentence supplies no facts. A group and an explicit exception remain separately auditable. `setting_status` distinguishes `TRIED` and `SELECTED`. A bare selection can cite a linked trial fact from the preceding sentence when the value and actor match.

For stage 3, start with `document.methodology_facts` and `document.entity_registry`. Use `USE`, `TRAIN`, `EVALUATE`, and `INFERENCE` as candidates for artifact use and `CREATE` as a candidate for creation. Examine the actor, assertion, arguments, and evidence before deciding an artifact's role. Registry IDs can be missing for bare names. Citations remain accessible through `Sentence.raw_text` and `pdf_spans()`. Source linkage, artifact identity and centrality, and decisions about reporting completeness belong to later stages.

The extractor is English and heuristic. Parser errors, implicit agents, nonadjacent or ambiguous references, and numerical or instructional content outside parsed prose can leave evidence unresolved. For example, an agentless passive without an explicit study frame can have a local artifact target and an unknown actor. `SELECTED` records a stated choice, with downstream use and applicability still to be checked. Test outputs and pilot diagnostic outputs stay separate from the archived S1 evaluation. [Synthetic tests](test_methodology.py) · [Evaluation history](evaluation/s1/README.md)

## Experimental artifact evidence for D-a and D-b

Stage 3 projects DATASET and MODEL mentions from the S1 entity registry and attaches evidence from `methodology_facts`. Existing entity IDs, aliases, mention locators, and roles remain available. Exact argument names and unnamed artifact phrases can supply provisional candidates. A versioned projection retains the underlying entity ID when the original registry grouped multiple releases. Unqualified mentions cannot donate a source to a specific release by themselves. [Artifact projection](artifacts.py) · [Shared analysis](document_analysis.py)

```bash
python3 -B POC/experiments/run.py --method s1 --inspect-artifacts --output POC/experiments/runs/stage3-artifacts
python3 -B -m unittest discover -s POC/experiments -v
python3 -B POC/experiments/check.py
```

`--inspect-artifacts` adds `artifact_diagnostics` and `methodology_facts` to each paper JSON. The regular S1 report remains available under `s1`. In Python, use `DocumentAnalysis.artifact_diagnostics` with the adapted S1 parser. Each artifact carries its name, type, release or checkpoint cue, registry link when available, mentions, roles, facts, source pointers, and rule-tagged signals. An affirmative, asserted action attributed to the current work supplies evidence of use. Dataset creation, initialization from a checkpoint, fine-tuning, training from scratch, and architecture mentions have distinct signals. A comparison can support centrality. A comparison statement alone leaves actual use unresolved, since it may rely on reported results. Main experiment and results-section cues provide provisional centrality evidence.

The source linker recognizes adjacent pointers, explicit provenance clauses, a unique adjacent referent in the same paragraph, and exact artifact mentions across sections. A citation following a coordination can remain ambiguous. The reference index uses existing PDF reference blocks and supports numbered and common author–year entries. URLs, DOIs, and explicitly named releases are recorded as stated. Resolution describes the evidence present in the input cache. It does not involve fetching URLs or supplements. The diagnostic distinguishes `ASSIGNED`, `AMBIGUOUS`, `UNRESOLVED`, and `UNAVAILABLE` sources and keeps unresolved pointer and supplement locators. [Source pointers and bibliography](artifact_sources.py) · [Controlled tests](test_artifacts.py)

Qualification and source status are evaluated independently. A statement can establish an existing, central dataset while its citation remains unresolved. A bare name can have a source link and still have unknown type. D-b qualification also needs evidence of pretrained weights. The diagnostic keeps article-level coverage `UNVERIFIED` and D-a/D-b `UNCLEAR`. The rubric requires coverage of every relevant artifact, including those the extractor misses. [Rubric](../rubric/codebook.md)

Stage 4 can join `artifact_id` and `entity_id` to `facts[].fact_id` and the shared methodology facts. The artifact-specific initialization and comparison frames are in `artifact_frames`. Keep `sentence_id`, argument spans, and the centrality signal when linking artifacts to experiments. The extraction is heuristic. Implicit agents, provisional names, irregular or multiline references, citations governed by complex clauses, and separately hosted material can leave cases unresolved. Tables and complete inventories remain outside this stage.

## Experimental inventory and setup evidence for E-a–E-c

Stage 4 groups affirmative TRAIN, EVALUATE, and INFERENCE facts by compatible model, dataset, and task evidence. A predicate can identify a group of models with one procedure. The registry keeps that group without constructing a model-by-dataset product. It distinguishes main results, comparisons, auxiliary work, other work, and unresolved roles. Explicit table captions can support main or auxiliary status when they identify a unique experiment. Table cells remain outside this stage. [Inventory](experiment_registry.py) · [Setup evidence](experiment_evidence.py) · [Rubric](../rubric/codebook.md)

```bash
python3 -B POC/experiments/run.py --method s1 --inspect-experiments --output POC/experiments/runs/stage4-experiments
python3 -B -m unittest discover -s POC/experiments -v
python3 -B POC/experiments/check.py
```

`--inspect-experiments` emits `experiment_diagnostics` with experiment IDs, participating artifact and entity IDs, execution facts, modes, assigned setup evidence, member-level assessments, and unresolved links. It also emits `methodology_facts` and an enriched copy of `artifact_diagnostics`. The stage 3 projection is available separately through `DocumentAnalysis.artifact_diagnostics`. The default S1 report stays under `s1`.

- E-a links a described split and the training or inference procedure. A split can apply across experiments that explicitly share one named dataset. A split for one dataset leaves other named datasets in the group unresolved. Zero-shot and few-shot execution can supply inference evidence.
- E-b distinguishes a search method, a tuning mention, and an explicit declaration of no search. A local baseline statement applies to the identifiable baseline. A group declaration requires textual scope. Conflicting search declarations remain unresolved.
- E-c retains trials separately from selected settings. An identifiable default needs both a parameter and a stated implementation version. Explicit local exceptions override shared values for the named model. Conflicting values otherwise stay visible. The small profiles list potentially relevant fields. They never impose a fixed checklist, and supported settings give partial evidence until relevant-setting coverage can be established.

The stage 3 pilot audit found 853 candidate records. Five received a source. The main-results role remained unresolved for 848 records, origin for 825, current use for 760, and pretrained weights for 400 of 404 model candidates. Reasons overlap. The `Entropy` candidate inherited `MODEL` from a training-object heuristic applied to an ambiguous, flattened PDF span. The registry now requires an independent nominal type cue and an execution link before it adds D evidence for a main experiment or comparison. The augmented output records each change in `artifact_updates` with its earlier and revised reasons. Source linkage remains the result of stage 3.

Article-level E coverage remains `UNVERIFIED` and the experimental article-level status remains `UNCLEAR`. Repeated named runs with sparse setup descriptions can remain ambiguous or be combined by the lightweight identity rules. The setup extractor handles English prose and lacks table reconstruction or full run-level coreference. For stage 5, use `experiment_id`, `execution[].fact_id`, and the sentence/PDF locators as optional anchors. Inspect the original `methodology_facts` for current human evaluation, annotation, and `INSTRUCT` with `audience=HUMAN`. Human studies can also occur outside the computational experiment inventory.

## Experimental human-study and instruction evidence for H-a

Stage 5 uses the shared `ANNOTATE`, `EVALUATE`, `INSTRUCT`, and reuse facts, with a small additional frame for surveys, recruitment, and questionnaires. It retains current studies, studies from other work, reuse of previously annotated data, automated evaluation, and unresolved candidates as distinct evidence types. The study record can link to an existing `experiment_id` through a fact or a unique local entity scope. A computational experiment is optional. [Study registry](human_studies.py) · [Rubric](../rubric/codebook.md)

```bash
python3 -B POC/experiments/run.py --method s1 --inspect-human-studies --output POC/experiments/runs/stage5-human-studies
python3 -B -m unittest discover -s POC/experiments -v
python3 -B POC/experiments/check.py
```

`--inspect-human-studies` adds `human_study_diagnostics` and the linked `methodology_facts` to each paper report. Use `DocumentAnalysis.human_study_diagnostics` to access the same data in Python. Diagnostics include scoped negative declarations, study facts, instruction blocks, material references, links and unresolved reasons. Each instruction block carries PDF text offsets and sentence IDs. Per-study H-a distinguishes a candidate full instrument, partial material, and uncertainty. At article level the inventory is unverified. An explicit broad declaration may support inapplicability. Lack of recruitment or external annotation does not exclude work performed by the authors.

The instruction pass reads the existing blocks and headings, including embedded appendices. It recognizes directives, survey questions, response options, and headed criterion lists. Full material requires an explicit indication of completeness and operative content with a response format. The heuristic supplies evidence for review. Written descriptions and excerpts stay partial. Direct study names, explicit sharing, and uniquely compatible local context can support linkage. A generic block with competing studies remains unresolved. The input exposes embedded material. References to other attachments and URLs are recorded with availability relative to the PDF cache. H-x and H-y remain descriptive. [Instruction evidence](instruction_evidence.py) · [Controlled tests](test_human_studies.py)

### Validation priorities for stage 6

Stages 2–5 expose shared sources of error. PDF extraction can put headers, footnotes, tables, and neighbouring lines into the same parsed clause. An incorrect dependency or a missing passive agent can change the action, object type, negation, or study actor. Bare artifact and study names make cross-section identity uncertain. Even a correctly located citation, setting, or instruction can be assigned to the wrong object. Coverage remains a separate question, since finding some objects does not establish a complete inventory.

Validate fact detection and actor/scope, object identity, evidence linkage, and final coverage separately. Use independently annotated examples of found and missed objects from English prose and difficult PDF layouts. Include mixed scopes, passive actors, previously annotated data, model prompts, and study instruments. Keep the ten pilot PDFs for regression and error inspection. Use separate annotated data for quality estimates, and compare the rules with and without context and linking before expanding the architecture.

## What the initial pilot showed

- **S1** found a dedicated heading in all ten cached papers, including `7 Limitation`. It returned support for a concrete limitation in four papers and for a search procedure or explicit no-search statement in five. For H, it found partial instruction cues in three and returned `UNCLEAR` in seven at the detail level. These counts describe the original run on development papers. The current S1 preserves those cues while abstaining at criterion level when coverage is unresolved.
- **Retrieval** ran with the pinned MiniLM model on the ten papers. Average BM25–hybrid candidate overlap varied from 0.19 to 0.52 by detail, measured as Jaccard similarity. Both methods ranked the expected L-b passage second in the controlled example. The additional semantic ranker changes the candidate set. Its effect on evidence recall and classification remains to be measured with frozen references.
- **Verification** covered 11 controlled rule cases, 345 source-location checks, and a 60-record manifest fixture. A later standalone S1 run emitted `COMPLETE` for four L cases and `UNCLEAR` for the other criterion decisions on the ten papers. A local test endpoint verified every standalone generative condition and checked that all 40 S4 prompts for the ten papers contained the full ordered passage set. Later Qwen and GPT sections document model inference on development papers. Accuracy against adjudicated references remains pending. [Initial pilot summary](results/pilot-summary.json) · [Controlled checks](results/controlled-checks.json)

## Reproduce the pilot

Run from `NLP_topic4/POC/experiments` with Python 3.11 or later. Each run uses a new output directory.

```bash
python3 check.py
python3 run.py --output runs/pilot-lexical
```

To add dense retrieval, install `requirements-dense.txt` in a virtual environment and download the pinned encoder files. The runner verifies both SHA-256 digests before loading the model.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dense.txt
mkdir -p models/minilm
minilm_revision=855bcf54d21334332f75db10bdd48970ff0ef547
minilm_base="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/${minilm_revision}"
curl -fL "${minilm_base}/onnx/model.onnx" -o models/minilm/model.onnx
curl -fL "${minilm_base}/tokenizer.json" -o models/minilm/tokenizer.json
.venv/bin/python check.py --dense-model-dir models/minilm
.venv/bin/python run.py --dense-model-dir models/minilm --output runs/pilot-hybrid
```

### Standalone runs

Select one method with `--method` or repeat the option to compare several methods over the same inputs. Without `--method`, the CLI follows the pilot defaults. S4 is opt-in. The same manifest and role selection work for all methods.

```bash
llm_url=http://127.0.0.1:8080/v1/chat/completions
llm_model=YOUR_LOCAL_MODEL_ID
python3 run.py --method s1 --output runs/s1
python3 run.py --method s2 --llm-url "$llm_url" --llm-model "$llm_model" --output runs/s2
python3 run.py --method s3-bm25 --llm-url "$llm_url" --llm-model "$llm_model" --output runs/s3-bm25
.venv/bin/python run.py --method s3-hybrid --dense-model-dir models/minilm --llm-url "$llm_url" --llm-model "$llm_model" --output runs/s3-hybrid
python3 run.py --method s4 --llm-url "$llm_url" --llm-model "$llm_model" --output runs/s4
```

For S3 ranking diagnostics use `--retrieval-only` without an LLM endpoint. For a local comparison, configure one model and enough context for the longest full-document prompt plus the output budget. The standard local runner requests temperature 0 and defaults to 384 output tokens. It sends the full constructed prompt and records server-reported token usage and errors when available. A local test endpoint verified standalone request and response handling for every LLM condition, including S4.

Run outputs include one JSON per paper under `papers/` and aggregate diagnostics in `summary.json`. Evidence IDs resolve to the original PDF page and zero-based, end-exclusive character offsets in the cached page text. Masked pages are excluded. The summary records input and code digests, rule counts, BM25 and hybrid candidate overlap, and timing. Candidate scores are ranking scores. Section detection is heuristic and the input scope is the masked PDF with embedded appendices. Separately hosted supplements, external material, and venue-specific compliance claims would require a wider, explicitly matched evidence scope.

## Seeded S2 protocol

Open [S2 seeded experiments](notebooks/S2_seeded_experiments.ipynb) for a step-by-step walkthrough and a replay of the [recorded Qwen development run](results/s2-seeded-qwen-pilot.json). The baseline uses the existing S2 prompt. Five fixed seeds probe sampling variability. Matched seeds also compare forward and reverse page order on real papers, and compare the position or removal of decisive evidence in two short controlled examples.

To run the same workflow over the development manifest, start a local Chat Completions server, then run:

```bash
python3 s2_repeats.py --llm-url "$llm_url" --llm-model "$llm_model" \
  --runtime "SERVER_VERSION MODEL_REVISION QUANTIZATION CONTEXT HARDWARE" \
  --suite real --original-only --output runs/s2-seeded
```

Use `--suite controlled` for the short controls, `--suite position` for a beginning/middle/end probe, `--paper-id` and `--criterion` to select a smaller real-paper run, or `--original-only` for the forward-order S2 baseline. The sampling default is 0.2 and seeds are 11, 22, 33, 44 and 55. Set `--temperature 0` to run at the Phase 2 decoding setting. Each seed is sent to the server. The server and model determine whether seeded decoding is reproducible. The runner stores request templates and raw replies, including malformed ones. It records whole-response Markdown fences separately and validates the JSON inside them. Use `--resume` with the same configuration to continue missing attempts. It preserves recorded failures.

Seed agreement, page-order sensitivity, and controlled-case accuracy address distinct questions. Once human labels match the masked PDF scope, use `score.py --run runs/s2-seeded --references path/to/references.jsonl` to score the majority label for original-order real papers. A majority requires more than half of all planned draws. When some replies are valid but no label reaches a majority, the export is `UNCLEAR`. If every reply fails, the export has no prediction.

## S4 full-paper pilot

Open [S4 full paper with a rubric](notebooks/S4_full_paper_rubric.ipynb). The notebook defaults to replay. Set `MODE = "live"` to fetch the pinned Qwen and llama.cpp files, launch a loopback-only server, run paired inference, and stop the server. First-time setup requires about 1.15 GB. Assets are SHA-256 checked and cached in `POC/experiments/models/qwen-s4/` (ignored by Git). The automatic CPU binary is Linux x86-64. To use another platform, install llama-server with JSON schema and tokenization endpoints and set `SERVER_BIN` in the notebook or use `--server-bin` in the launcher. Prepare the development PDFs and text caches using the commands under [The 60-paper handoff](#the-60-paper-handoff).

From `NLP_topic4/POC/experiments/`, the same configuration is available on the command line:

```bash
python3 qwen_runtime.py --paper-id 2024.eacl-long.27 --output runs/s4-demo
python3 qwen_runtime.py --output runs/s4-dev-all
```

| Decision | Paired S4/S3 protocol |
| --- | --- |
| Source data | Original-order masked PDF text and embedded appendices. Use the fixed 10-paper dev manifest. Evaluate L/D/E/H separately. |
| S4 vs S3 | S4 sees every passage. S3-BM25 ranks up to three passages per detail and sees the union in document order. Both arms share the same 90-word passages, short IDs, question, rubric, JSON schema, and model. This profile uses a 90-word stride to retain all extracted text without overlap. The original runner retains its 70-word default. |
| Model | Qwen2.5-1.5B-Instruct Q4_K_M pinned by revision and hash, llama.cpp b12907, 32,768-token window, temperature 0, seed 11, 384 output tokens. The launcher checks the rendered prompt and output budget before inference. |
| Measurement | 8 calls on one paper, 80 calls on 10 papers. Compare paired decisions, failures, prompt/completion tokens and mapped evidence. Human references are required for accuracy. Review coverage of each applicable detail and object before calling a citation sufficient. |
| Repeats | For a separate sampling analysis, run the same case list three times with `--temperature 0.2`, seeds 11, 22 and 33, and distinct output directories. Compare only matching seeds across arms. |
| RQ4 handoff | This paired Qwen run is a development control. The primary held-out comparison uses S1, S2 and S3-BM25 with a shared local LLM configuration for S2 and S3-BM25. |

The initial pilot used a 70-word stride for 90-word passages. Three dev papers exceeded Qwen's context after reserving the output budget. At stride 90, all 40 S4 prompts fit. Keep stride settings visible when reading the pilot and choose one frozen stride for the full comparison. With live output, `requests.jsonl` contains exact prompts and raw responses, `papers/` stores score-compatible decisions and source locators, and `summary.json` records settings and failures. The separate `.server.log` records runtime messages. The [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf) and [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12907) identify the bundled profile.

## GPT comparisons for S3 and S4

Open [S3](notebooks/S3_gpt_comparison.ipynb) for BM25 and hybrid retrieval, including the original versus expanded context comparison. Open [S4](notebooks/S4_gpt_comparison.ipynb) for the paired BM25 versus full-document rubric comparison. Both default to preview and write exact requests locally under `runs/`. Select `openai` to use `gpt-6-luna` with `OPENAI_API_KEY` or the private notebook prompt. Select `local` for Llama or another schema-capable loopback model. The OpenAI runs use strict evidence output and omit seeds. They record request and response data, including citation validation results. Preview is a pipeline check and makes zero API calls.

## RQ4 experiment plan

**Evaluation target.** RQ4 asks whether the system reproduces an adjudicated reporting judgment and identifies evidence a human can verify. The primary comparison uses real papers in their original order with all substantive content in the frozen scope. Keep author checklist declarations hidden from raters and systems, retain the original page numbers, and check that masking preserves surrounding paper text. The recorded Qwen page-reversal and synthetic experiments document development behavior. Reuse them as optional smoke tests.

### 1. Freeze the inputs and systems on development data

- Use the 10 development papers in `POC/data/manifest.csv` (7 regular development papers and 3 selected on D1) for configuration checks. Freeze the questions, rubric and prompt versions, label schema, extraction and masking procedure, and model settings at F4 before opening the held-out labels. Llama-3.1-8B-Instruct is a candidate. The final model and tokenizer revisions, model file digest, quantisation, server version, context limit and hardware still need to be recorded. The Qwen and GPT runs document separate development profiles.
- Adjudicate labels on the same masked PDFs used by the systems, including references and embedded appendices. Raters may verify the identity of a dataset cited in the PDF, with the attribution locator recorded in that PDF. Track evidence lost during extraction, including unreadable tables or figures.
- Run S1, S2 and S3-BM25 on the same development papers for L/D/E/H (80 calls across S2 and S3). Use the same local model for S2 and S3-BM25, temperature 0, up to 384 output tokens, and no supplied seed. Before F4, check the rendered full-text S2 prompts against the selected tokenizer and context limit with room for the output budget. The single-call S2 runner sends the full prompt. Record failed extraction or context overflow as a failed input. The primary S3-BM25 configuration uses the shared rubric and passage IDs described above.
- Use S4 as the explanatory comparison on dev. Run S4 and its paired S3 control with the same `--paired-rubric --passage-stride 90` settings. Budget 80 calls across both arms on 10 papers, or 40 extra calls if matched-profile S3 outputs are already available. Treat legacy S3 as a separate run. S2 and S4 both receive the complete content, while S4 also receives the rubric and returns evidence IDs. The contrast includes the rubric, output format, and raw-page versus passage-ID representation. S4 and S3 use the same rubric and evidence contract with different passage selection and context lengths. Base any claim about relative performance on paired cases. Confirm in the final configuration that S4 includes all ordered passages in scope.
- For a reproducibility check, repeat S2 on all 10 intact dev papers with `s2_repeats.py --suite real --original-only` at temperature 0.2 with seeds **11, 22, 33, 44 and 55** (200 calls). Report label agreement, failed calls and majority availability. If dev references are ready, compare each seed with the majority at that same temperature. A majority requires at least three votes from the five planned calls. Use `UNCLEAR` if some valid replies exist but none reach the threshold, and record a missing prediction if all calls fail.

### 2. Run the fixed held-out comparison

- Use all 50 held-out papers for each of L, D, E and H. This combines the 40 `main` papers with the 10 D1-enriched `supplement` papers for RQ4, for 200 paper–criterion pairs before exclusions. Pass the approved `manifest_eval.csv` and masked cache explicitly. Group versions by Anthology identity and require adjudicated labels and locators for the same scope and cache digest. Use S1, S2 and S3-BM25 with the frozen settings (400 calls across S2 and S3). S4 is a paired development control.
- `score.py` currently provides classification metrics by sample role and criterion. For the planned primary result, pool the predictions and references from both roles for each criterion before computing per-class precision, recall and F1, confusion matrices, and macro-F1 over reference-supported classes. Average the four criterion-level macro-F1 scores when all four are available. The pooled scores and H4 intervals require an analysis step beyond the current scorer.
- Exclude and count human `UNCLEAR` labels. Count system `UNCLEAR` and missing predictions as errors on resolved cases. Report the failure counts and decision coverage, the share of resolved cases where the system emits a substantive label. The current scorer accepts missing labels within existing result files and raises an error when a referenced paper has no result file. The end-to-end analysis must preserve those failed papers in the evaluation roster and count their missing predictions.
- For H4, report S3−S1 and S3−S2 differences with paired 95% percentile intervals from 2,000 paper-level bootstrap replicates using analysis seed 42. Each draw keeps all criteria and methods for that paper together. Recalculate classes with reference support within each draw and redraw if a primary criterion lacks resolved cases. For S1 on L, report its `COMPLETE` rate, the human rate, and the false-positive and false-negative counts. This preserves the direction of the H4 prediction while showing which decisions produced the difference.

### 3. Explain disagreement using real evidence

- **Record natural case features from human annotations.** Before looking at model outputs, tag where the supporting evidence appears (main text, embedded appendix, or multiple locations), the number of applicable objects, and whether support lives in a table or figure. Use the reporting rubric to identify the objects, such as main experiments for E and participant studies for H. Summarize counts and errors by these features as descriptive diagnostics. Examples include an E case where one experiment reports final settings and a second omits them, and a D case where attribution appears in an appendix.
- **Trace the failure.** For each disagreed paper–criterion pair, check whether the human-located evidence survived extraction, whether it reached the model's context, and whether the verdict follows from it. Record the first identifiable failure and keep an unresolved category. For S2, any extracted evidence within scope enters the original-order prompt, so a wrong label can reflect missed, misinterpreted or misaggregated evidence. Use S3 logs and its retrieved-span recall to identify candidate sets missing reference evidence. An absent reference span is a diagnostic flag; the reviewer should check whether another valid supporting span is present. For `ABSENT` or `NOT_APPLICABLE`, inspect the search and applicability decision in the intact paper.
- **Validate citations independently of labels.** For outputs claiming support, check that each passage or quote resolves to the retained source and assess whether the cited passages jointly support the claimed details for the right objects. For `COMPLETE`, verify coverage of all applicable required details and objects. Among predicted `COMPLETE` or `PARTIAL` outputs, report the share with locatable evidence and the share with enough substantive support. Among resolvable reference `COMPLETE` or `PARTIAL` cases, report the share with both the exact label and valid evidence. Give the numerator and denominator for each rate. Use a second reviewer on a preselected 20% subsample and adjudicate disagreements. Report evidence metrics for systems that make evidence claims. The current S2 output contains only a label, so cite evidence validity as unavailable for S2. S1 rule locators can be evaluated where the output makes a comparable detail claim.
- **Use a targeted gold-evidence check if a failure remains ambiguous.** On development `COMPLETE` cases with sufficient adjudicated evidence, rerun S3 with that evidence in the same rubric and output format. Keep model and decoding fixed. Select the cases before inspecting these additional outputs. Report it as a diagnostic conditional on supplied evidence. A label rescued by this check suggests a problem with the retrieved context. A persistent error directs inspection to the rubric or interpretation. Omission and applicability judgments require the full evidence scope.

### Published precedents

- ConfReady evaluates direct prompting and RAG on ACL papers. On ACL Main Long, Llama-3.1-405B reached 75.83% with direct prompting over parsed TeX and 81.93% with contextual RAG over TeX. Its checklist-answer references and RQ4's adjudicated reporting labels capture different targets. [Galarnyk et al., EMNLP 2025, Table 2](https://aclanthology.org/2025.emnlp-demos.49.pdf#page=6)
- QASPER asks questions over full NLP papers, scores answers and evidence separately, and uses an oracle with human-selected evidence to diagnose answering conditional on evidence. On its test set, its strongest listed full-paper evidence selector reached 39.37 Evidence-F1, compared with a 71.62 human estimate. [Dasigi et al., NAACL 2021, Tables 3–4](https://aclanthology.org/2021.naacl-main.365.pdf#page=7)
- ALCE separates answer correctness from whether citations jointly support a claim and whether individual citations contribute. For RQ4, apply that distinction using human review of detail and object coverage. [Gao et al., EMNLP 2023, §3.3 and §6](https://aclanthology.org/2023.emnlp-main.398.pdf#page=4)

<a name="the-60-paper-handoff"></a>

## Running and scoring the held-out comparison

The repository has two fixed manifests. [Development](../data/manifest.csv) contains 10 papers. [Held-out evaluation](../data/manifest_eval.csv) contains 40 main and 10 D1-enriched papers. Run development and held-out jobs separately. Follow the [PoC leakage controls](../README.md#get-the-papers-after-cloning-or-pulling).

To prepare the development input on a fresh checkout, run these commands from the **repository root**:

```bash
python -m pip install -r POC/requirements.txt
python POC/collection/download_sample.py --roles development development_H
python POC/scripts/prepare_documents.py
```

Source PDFs and generated caches are local. The S2 and S4 records support replay without those inputs. The S3 replay verifies the compatible prompt, retrieval and cached text before attaching saved decisions.

From `POC/experiments`, pass the approved held-out manifest, prepared cache and frozen local model ID explicitly:

```bash
rq4_model_id=YOUR_FROZEN_LOCAL_MODEL_ID
python3 run.py --manifest ../data/manifest_eval.csv \
  --cache-root /path/to/masked-cache --role main --role supplement \
  --method s1 --method s2 --method s3-bm25 \
  --llm-url http://127.0.0.1:8080/v1/chat/completions --llm-model "$rq4_model_id" \
  --llm-max-tokens 384 --top-k 3 --passage-stride 70 --output runs/rq4-heldout
```

The repeated role filters select both held-out groups. The runner rejects duplicate paper IDs, detects identical caches among processed inputs and rejects known development papers assigned to held-out roles. Keep alternate versions under the same paper identity before freezing the manifest.

The runner accepts custom manifests with `paper_id,sample_role,pages_file`. `pages_file` is optional and is resolved relative to the manifest. Without it, the runner uses `<cache-root>/<paper_id>/pages.json`. It rejects duplicate paper IDs and known development papers assigned to a holdout role. Keep alternate versions of a paper in the same split.

When frozen references are available for this input scope, run the scorer:

```bash
python3 score.py --run runs/rq4-heldout --references /path/to/frozen-references.jsonl
```

Each JSONL row has `paper_id`, `criterion`, `label`, `scope`, and `pages_sha256` for the masked PDF cache. Optional `evidence` maps detail IDs to reference `{page, start, end}` spans in that cache. The scorer reports classification and decision coverage by role and criterion, and reference-span recall separately for retrieved and cited passages using exact span containment. Human review assesses whether the cited material supports the reported details and objects. Use the pooled analysis and failure handling above for the primary RQ4 result.
