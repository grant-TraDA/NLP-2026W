"""B2+conf: plain RAG plus its own verbalised confidence, thresholded.

The proposal's gate table lists this arm between B2 and G0 ("B2 plus post-hoc
verbalised confidence, thresholded, one extra LLM call"), and the Phase 2
result table asks for it alongside B1, B2 and G0-G3. It is the cheapest
baseline any abstention claim has to beat, and the one a practitioner reaches
for first: ask the model how sure it is, refuse below a threshold.

It differs from G3 in what it is given and when. G3 sees the passages and the
question before any answer exists. B2+conf sees the answer B2 actually
produced and asks the model to rate its own work, which is the setting the
calibration literature finds LLMs are overconfident in -- so a report that
shows the gates beating it has said something, and one that does not has said
something louder.

Verbalised means verbalised: the model writes a number and the number is
parsed, rather than a probability being read off the logits. That is the arm
the proposal specifies, and it is why this module is the only scorer here
whose output depends on the sampling seed -- the same reason B2's answers do.
An unparseable reply is recorded as such, with `score: null`, and is reported
rather than silently coerced to a value.
"""

import re

import config
from src.support_judge import evidence_for

CONFIDENCE_SYSTEM_PROMPT = (
    "You rate how confident you are that an answer is fully supported by the "
    "passages it was drawn from. Reply with a single integer from 0 to 100 and "
    "nothing else: 100 means every claim in the answer is stated in the "
    "passages, 0 means none of it is."
)

NUMBER = re.compile(r"\d{1,3}")


def build_confidence_prompt(question, answer, hits):
    passages = "\n\n".join(
        "[{rank}] {text}".format(rank=hit["rank"], text=hit["text"]) for hit in hits
    )
    return (
        f"Passages:\n\n{passages}\n\n"
        f"Question: {question}\n\n"
        f"Answer: {answer}\n\n"
        "How confident are you that this answer is fully supported by the "
        "passages? Reply with a single integer from 0 to 100."
    )


def parse_confidence(text):
    """The first integer in 0..100, or None if the reply does not contain one."""
    for match in NUMBER.finditer(str(text)):
        value = int(match.group())
        if 0 <= value <= 100:
            return value
    return None


def run_confidence(run, answers, generator, seed=0, progress_every=25):
    """One extra generation per answered row; abstentions are not rated."""
    print("arm B2+conf (verbalised confidence over B2's own answer)...")
    if not hasattr(generator, "model") and config.CORPUS in config.SENSITIVE_CORPORA:
        raise RuntimeError("the course corpus may not be sent to an API backend")
    by_id = {row["query_id"]: row for row in run}
    rows, unparsed = [], 0
    for index, answer_row in enumerate(answers, start=1):
        query_id = answer_row["query_id"]
        if answer_row.get("abstained"):
            rows.append(
                {
                    "query_id": query_id,
                    "arm": "B2+conf",
                    "answered": False,
                    "score": None,
                    "confidence": None,
                    "raw": None,
                }
            )
            continue
        hits, no_citation = evidence_for(answer_row, by_id[query_id])
        prompt = build_confidence_prompt(
            answer_row["question"], answer_row["answer"], hits
        )
        raw = generator.generate(prompt, seed=seed, max_new_tokens=8)
        value = parse_confidence(raw)
        if value is None:
            unparsed += 1
        rows.append(
            {
                "query_id": query_id,
                "arm": "B2+conf",
                "answered": True,
                # the gate score, on the same 0..1 scale as every other gate
                "score": None if value is None else value / 100.0,
                "confidence": value,
                "raw": str(raw)[:64],
                "no_citation": no_citation,
            }
        )
        if index % progress_every == 0 or index == len(answers):
            print(f"  [{index}/{len(answers)}]")
    rated = [r for r in rows if r["answered"]]
    print(
        f"B2+conf: {len(rated)} answers rated, {unparsed} replies with no parseable "
        f"number, {len(rows) - len(rated)} abstentions skipped"
    )
    return rows
