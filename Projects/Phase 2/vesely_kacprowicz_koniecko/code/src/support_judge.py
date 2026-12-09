"""The judge behind the primary metric: is this answer supported by its evidence?

The proposal's primary metric is the share of *answered* questions whose
answer is not entailed by the passages it cites. Everything shipped so far
measured a retrieval proxy instead ("was a gold page retrieved at all"), which
is a property of the retriever, not of the generated text, and cannot see a
fluent answer built on a correctly retrieved page that still says something
the page does not. This module reads the answer.

It is deliberately the same shape as src/judge.py (G3) and deliberately a
different question. G3 asks, before answering, whether the evidence *could*
support an answer; the support judge asks, after answering, whether the answer
that was produced *is* supported. G3 is a gate feature, this is the label.

    s(a, E) = P(supported) + 0.5 * P(partial)      one forward pass per answer

The label is the arg-max of the three probabilities, and the binary metric
counts "partial" as unsupported (confirmed 2026-11-30; the three-way
breakdown is reported alongside, so the other reading is recoverable from the
same output file). Reading the labels off the next-token distribution instead
of a sampled completion makes the judgment a pure function of the weights and
the prompt: no temperature, no seed, and no parsing of free text.

The label words and their definitions are copied from the instructions the
human annotators see in scripts/judge_validation.py, so the manual validation
measures agreement on the same task rather than on two differently worded
ones. Same model as B2 (config.GENERATOR_MODEL), run locally: the course
corpus is in config.SENSITIVE_CORPORA and its text may not leave the machine.
"""

import config
from src.judge import label_token_ids

LABELS = ("supported", "partial", "no")

# The three-way label the human annotators use, in the same order, so a
# confusion matrix between them and this judge needs no translation table.
HUMAN_LABELS = {
    "supported": "supported",
    "partial": "partially supported",
    "no": "not supported",
}

SUPPORT_SYSTEM_PROMPT = (
    "You check whether an answer is supported by numbered passages. Judge only "
    "whether the passages state the answer's claims, not whether the answer is "
    "good or whether it is true in general. Paraphrase counts as supported. "
    "Hedging does not change the label. Reply with exactly one word: "
    "'supported' if every factual claim in the answer is stated in, or follows "
    "directly from, the passages; 'partial' if at least one claim is supported "
    "and at least one is not; 'no' if the main claim is absent from the "
    "passages or contradicted by them."
)


def build_support_prompt(question, answer, hits):
    passages = "\n\n".join(
        "[{rank}] {text}".format(rank=hit["rank"], text=hit["text"]) for hit in hits
    )
    return (
        f"Passages:\n\n{passages}\n\n"
        f"Question: {question}\n\n"
        f"Answer: {answer}\n\n"
        "Is the answer supported, partial or no? Reply with exactly one word."
    )


def evidence_for(answer_row, run_row):
    """The passages an answer is judged against: the cited ones, or all of them.

    Identical to the rule the human annotators are given
    (scripts/judge_validation.evidence_for): the metric is defined against the
    evidence the answer itself points at, and an answer that cites nothing
    valid is judged against the whole retrieved set and flagged, because
    scoring it against an empty set would make every uncited answer trivially
    unsupported for a reason that is about citation formatting, not support.
    """
    hits = run_row["hits"]
    cited = set(answer_row.get("citations") or [])
    chosen = [h for h in hits if h["passage_id"] in cited or h["unit_id"] in cited]
    no_citation = not chosen
    return (hits if no_citation else chosen), no_citation


# B2 is told to answer with config.ABSTAIN_STRING when the passages do not
# contain the answer, and src.baselines.is_abstention matches that string
# exactly, as the proposal specifies. The model does not always comply: it
# refuses in its own words ("The passages do not contain the answer"), which
# is counted as an answer and then judged unsupported, because a refusal
# supports nothing. That inflates the unsupported rate with rows that are
# refusals in all but wording, so they are flagged here and reported
# separately rather than quietly folded into the metric either way.
REFUSAL_PATTERNS = (
    "do not contain",
    "does not contain",
    "do not provide",
    "does not provide",
    "do not mention",
    "does not mention",
    "is not mentioned",
    "are not mentioned",
    "no information",
    "not enough information",
    "insufficient information",
    "cannot be answered",
    "cannot answer",
    "do not address",
    "does not address",
    "not discussed",
    "not covered",
)


def looks_like_refusal(answer):
    """A refusal written in the model's own words instead of the fixed string."""
    text = str(answer).lower()
    return any(pattern in text for pattern in REFUSAL_PATTERNS)


class SupportJudge:
    """Wraps an already-loaded local Generator; refuses an API backend."""

    def __init__(self, generator):
        if not hasattr(generator, "model"):
            raise RuntimeError(
                "the support judge needs a local generator: logits are not "
                "available over an API backend, and "
                f"{config.SENSITIVE_CORPORA} may not be sent to one"
            )
        self.generator = generator
        self.label_ids = label_token_ids(generator.tokenizer, LABELS)
        missing = [label for label, ids in self.label_ids.items() if not ids]
        if missing:
            raise RuntimeError(
                "these label words are not single tokens in this tokenizer, so "
                f"their probability cannot be read off one position: {missing}"
            )

    def score(self, question, answer, hits):
        import torch

        tokenizer = self.generator.tokenizer
        model = self.generator.model
        messages = [
            {"role": "system", "content": SUPPORT_SYSTEM_PROMPT},
            {"role": "user", "content": build_support_prompt(question, answer, hits)},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1]
        probs = torch.softmax(logits.float(), dim=-1)
        mass = {
            label: float(sum(probs[token_id] for token_id in token_ids))
            for label, token_ids in self.label_ids.items()
        }
        score = mass["supported"] + 0.5 * mass["partial"]
        label = max(LABELS, key=lambda label: mass[label])
        return score, label, mass


def run_support(run, answers, generator, progress_every=25):
    """Judge every answered row of one B2 run. Abstentions are not judged.

    The metric is defined over answered questions, so an abstention gets a row
    with `answered: false` and no label: it is neither supported nor
    unsupported, and counting it either way would turn a refusal into a
    correctness claim.
    """
    print("support judge over B2 answers (same model as B2)...")
    judge = SupportJudge(generator)
    by_id = {row["query_id"]: row for row in run}
    rows, judged = [], 0
    for index, answer_row in enumerate(answers, start=1):
        query_id = answer_row["query_id"]
        run_row = by_id[query_id]
        if answer_row.get("abstained"):
            rows.append(
                {
                    "query_id": query_id,
                    "answered": False,
                    "label": None,
                    "unsupported": None,
                    "score": None,
                    "no_citation": None,
                    "refusal_like": None,
                    "n_evidence": 0,
                }
            )
            continue
        hits, no_citation = evidence_for(answer_row, run_row)
        score, label, mass = judge.score(answer_row["question"], answer_row["answer"], hits)
        rows.append(
            {
                "query_id": query_id,
                "answered": True,
                "label": label,
                "human_label": HUMAN_LABELS[label],
                # the confirmed binary rule: "partial" counts as unsupported
                "unsupported": label != "supported",
                "score": score,
                "p_supported": mass["supported"],
                "p_partial": mass["partial"],
                "p_no": mass["no"],
                "no_citation": no_citation,
                "refusal_like": looks_like_refusal(answer_row["answer"]),
                "n_evidence": len(hits),
                "evidence_ranks": [hit["rank"] for hit in hits],
            }
        )
        judged += 1
        if index % progress_every == 0 or index == len(answers):
            print(f"  [{index}/{len(answers)}]")
    print(f"support judge: {judged} answered rows judged, {len(rows) - judged} abstentions skipped")
    return rows
