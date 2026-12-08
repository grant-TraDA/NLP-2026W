# Convenience targets; every target is a thin wrapper around `uv run python scripts/...`.
# No API key needed: setup, test, reproduce-pilot-rules, eda, dev-rules, leakage, pilot-llm-dry-run, runtime.
# Needs OPENROUTER_API_KEY in .env: every *-llm* target except the dry run.

PY      := uv run python
DATE    ?= $(shell date +%F)
MODEL   ?= meta/muse-ember
EFFORT  ?= medium
SLUG     = $(subst /,--,$(MODEL))
RUBRIC  ?= 2.0.0
PREFIX   = $(DATE)_pilot_14_$(SLUG)_rubric-v$(RUBRIC)_anon_effort-$(EFFORT)
RULES_PILOT := 2026-11-16_pilot_14_rule-baseline-v1_rubric-v2.0.0

.PHONY: setup test reproduce-pilot-rules eda dev-rules leakage pilot-llm-dry-run pilot-llm \
        pilot-llm-deepseek pilot-llm-secondary pilot-llm-memory-ablation pilot-llm-effort-low \
        pilot-llm-noexamples pilot-llm-deepseek-noexamples rubric-noexamples \
        eda-llm validate-run stability summary runtime results

setup:
	uv sync

test:
	uv run pytest -q

## Headline result without an API key (rule baseline vs adjudicated human labels on pilot_14).
reproduce-pilot-rules:
	$(PY) scripts/run_pipeline.py --split pilot_14 --stages download,parse,rules,validate

## EDA on eda_350 (downloads 350 PDFs, ~10 min the first time) incl. Limitations-heading rate per year.
eda:
	$(PY) scripts/run_pipeline.py --split pilot_14 --stages download,parse
	$(PY) scripts/run_pipeline.py --split dev_70 --stages download,parse
	$(PY) scripts/run_pipeline.py --split eda_350 --stages download,parse,leakage,rules,eda

dev-rules:
	$(PY) scripts/run_pipeline.py --split dev_70 --stages download,parse,rules

leakage:
	$(PY) scripts/02b_check_leakage.py

pilot-llm-dry-run:
	$(PY) scripts/05_run_llm.py --split pilot_14 --dry-run

## --- LLM runs (need OPENROUTER_API_KEY) ---------------------------------------------------------
pilot-llm:                       ## primary: muse-ember, anonymised, 3 repeats
	$(PY) scripts/05_run_llm.py --split pilot_14 --model meta/muse-ember --repeats 3

pilot-llm-deepseek:
	$(PY) scripts/05_run_llm.py --split pilot_14 --model deepseek/deepseek-v4.1-flash

pilot-llm-secondary: pilot-llm-deepseek

pilot-llm-memory-ablation:       ## same as rep1 but title/authors/affiliations NOT removed
	$(PY) scripts/05_run_llm.py --split pilot_14 --model meta/muse-ember --no-anonymize

## No-leak ablation: rubric without the pilot-derived examples (derived file, never hand-edited)
rubric-noexamples:
	$(PY) scripts/12_derive_rubric_variant.py --check

pilot-llm-noexamples: rubric-noexamples
	$(PY) scripts/05_run_llm.py --split pilot_14 --model meta/muse-ember --repeats 3 --rubric-examples none

pilot-llm-deepseek-noexamples: rubric-noexamples
	$(PY) scripts/05_run_llm.py --split pilot_14 --model deepseek/deepseek-v4.1-flash --rubric-examples none

pilot-llm-effort-low:            ## reasoning-effort ablation arm
	$(PY) scripts/05_run_llm.py --split pilot_14 --model meta/muse-ember --reasoning-effort low

eda-llm:                         ## automatic yearly series (350 papers)
	$(PY) scripts/05_run_llm.py --split eda_350 --model meta/muse-ember

## make validate-run RUN=<run_id>
validate-run:
	$(PY) scripts/07_validate.py --split pilot_14 --run $(RUN)

## make stability [DATE=2026-11-30] [MODEL=meta/muse-ember] [EFFORT=medium] [RUBRIC=2.0.0_noexamples]
stability:
	$(PY) scripts/10_stability.py --split pilot_14 --prefix $(PREFIX)

## make summary RUN=<llm run id>
summary:
	$(PY) scripts/08_summarize.py --split pilot_14 --rules-run $(RULES_PILOT) --llm-run $(RUN)

runtime:
	$(PY) scripts/11_runtime_summary.py

## Phase 2 tables (docs/phase2/tables), figures (docs/phase2/figures), numbers (docs/phase2/notes/results_numbers.json)
results:
	$(PY) scripts/13_phase2_results.py
	cd docs/phase2/figures && pdflatex -interaction=nonstopmode pipeline.tex >/dev/null && rm -f pipeline.aux pipeline.log
