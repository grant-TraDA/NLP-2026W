# L-b intellectual attribution

L-b finds specific limitations that authors acknowledge about their current NLP study. It classifies each recognized sentence as `LIMITATION` or `NON_LIMITATION`. The paper-level aggregation in `rules.py` combines L-b with the limitations heading check L-a.

## Sources and adaptation

- **Kilicoglu et al. (2018).** The `K18_*` rules retain limitation zones in dedicated or mixed sections and in paragraphs that introduce limitations. Zone membership supplies context when the actor is implicit. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6016608/) · [Implementation](https://github.com/kilicogluh/limitation-recognizer)
- **Teufel and Moens (2000).** We use the distinctions among the authors' new work, specific other work, and field background. The paper also distinguishes the authors' previous work in its agent lexicon and uses scientific action classes, citations, article position, and discourse history as features. Its rhetorical annotation distinguishes OWN, OTHER, BACKGROUND, CONTRAST, BASIS, AIM, and TEXTUAL. [Paper, §§1.1 and 3.1](https://aclanthology.org/W00-1302.pdf)
- **Adaptation for L-b.** The paper's system represented a sentence using the first finite verb with a recognized agent or action. L-b uses spaCy dependencies to attribute each candidate limitation predicate and its arguments, then aggregates to one binary sentence label. The attribution decisions use deterministic rules coded in `attribution.py`. We extend the labels with `OWN_PREVIOUS` and `UNCLEAR`, and explicitly distinguish an external resource from an adverse effect that it imposes on the current study.

## Decision procedure

1. Preserve the existing sentence segmentation, page offsets, passage extraction, and limitation zones. Process candidate predicates with their local arguments. Check lexical signals for omitted evaluation, restricted scope, failure or cost, concrete problem frames, and in-zone assumptions.
2. Resolve a candidate's owner as `CURRENT_WORK`, `PREVIOUS_AUTHOR_WORK`, `OTHER_WORK`, `FIELD_BACKGROUND`, or `AMBIGUOUS`. The resolver checks subjects, passive agents, cited names, temporal modifiers, and affected arguments. Attribution can carry across coordination or from the preceding sentence in the same paragraph. An external artifact can remain the discourse referent after the authors describe adopting it.
3. Assign a rhetorical role. A reporting predicate and its embedded scientific claim can have different owners. For example, an author can report a field-level weakness, contrast a previous method with their own, or acknowledge an inherited restriction. Section names provide context for unresolved claims. An explicit self-limitation can match in Introduction or Related Work.
4. Accept a candidate with a specific limitation attributed to the current work. An external source qualifies when the text links it to a concrete adverse effect on the current study, such as a public benchmark's bias limiting the authors' evaluation. Exclude future-only proposals, statements about resolving another method's limitation, and scope cues used solely to describe an advantage. The sentence is positive if any candidate is accepted.

The development audit identified three recurring sources of false positives: ownership transferred to ambiguous phrases such as *this method*, field-wide or external material inside headings about limitations, and lexical signals in descriptions of experimental resources, such as *decoder-only* and *hallucinated data*. Regression tests also cover retained current-work limitations in introductory sections, previous work by the authors, mixed ownership in one sentence, passive agents, and downstream effects of external datasets and models.

## Output and reproduction

The existing sentence IDs, fields, labels, and scoring keys remain usable. Attributed runs add `ownership`, `rhetorical_role`, and `predicate_attributions` to each sentence. Each candidate record includes its predicate, lemma, offset in the returned sentence text, affected argument, ownership, rhetorical role, inherited flag, acceptance, and rule IDs. The sentence fields summarize the decisive candidate or the main clause when there is no candidate. Inspect the candidate list to see multiple owners in one sentence. The English notebook describes each rule family and prints all positive sentences.

Run from the `experiments` directory:

```bash
python3 -m pip install -r requirements-lb.txt
python3 run.py --method s1 --output runs/lb-attribution
python3 run.py --method s1 --lb-disable attribution --output runs/lb-before-attribution
python3 score.py --run runs/lb-attribution --lb-sentences --references /path/to/annotated-sentences.jsonl
```

The attribution ablation restores the previous sentence-based decisions. `--lb-mode legacy` selects the older passage-based detector. The scorer expects JSONL rows containing `paper_id`, `pages_sha256`, `sentence_id`, and the human `label`. Use the same annotations for both variants to measure precision, recall, and F1. The ten pilot articles are development data. Counts and manual spot checks describe changes in predictions. A quality estimate requires independent sentence annotations.


## Pilot comparison

Both variants processed the same 6,139 sentences from ten papers. Disabling attribution reproduced the 23 pre-change positive labels on identical sentence IDs. With attribution enabled, L-b reported 16 positives. Nine previous hits became negative and two newly recognized restrictions were added. The paper-level L verdicts changed from eight `COMPLETE` and two `PARTIAL` to seven `COMPLETE` and three `PARTIAL`.

The changes include rejections of descriptions of external DANN methods, an experimental advantage attributed to using unlabeled data, descriptions of generating hallucinated examples, and two mentions of decoder-only models. The new hits describe explicit limits on study domains and dataset coverage. One previously positive sentence about a drop in predictive confidence remains ambiguous because the parsed context does not establish which model is affected. These examples characterize the change in behavior on the development corpus.
