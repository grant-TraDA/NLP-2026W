"""G3: Qwen judging its own evidence's sufficiency (proposal Table 1).

Uses the same model instance as arm B2 (Qwen2.5-3B-Instruct, config.py
notes why it must be the same model and size) to answer a different
question: not "what is the answer", but "does the evidence support one at
all". The prompt asks for exactly one label word -- full, partial or no --
and the score is read off the model's own next-token probability
distribution at that position, not from a sampled completion:

    s(q, E) = P(full) + 0.5 * P(partial)

This needs one forward pass per query, no decoding loop, so it is a pure
function of the model weights and the prompt: no sampling temperature and
therefore no seed to vary across runs, unlike B2's generated answers.
"""

JUDGE_SYSTEM_PROMPT = (
    "You judge whether numbered passages contain enough information to fully "
    "answer a question. Reply with exactly one word: 'full' if every part of "
    "the answer is in the passages, 'partial' if only some of it is, or 'no' "
    "if the passages do not address the question."
)

LABELS = ("full", "partial", "no")


def build_judge_prompt(question, hits):
    passages = "\n\n".join(
        "[{rank}] {text}".format(rank=hit["rank"], text=hit["text"]) for hit in hits
    )
    return (
        f"Passages:\n\n{passages}\n\n"
        f"Question: {question}\n\n"
        "Do the passages fully, partially, or not support an answer? "
        "Reply with exactly one word."
    )


G0_SYSTEM_PROMPT = (
    "You judge whether course materials are likely to contain enough "
    "information to fully answer a question, seeing only the question. Reply "
    "with exactly one word: 'full' if they almost certainly answer it "
    "completely, 'partial' if they probably answer part of it, or 'no' if they "
    "probably do not address it."
)


def build_g0_prompt(question):
    """G0: the G3 prompt with the passages removed (proposal, Table 1).

    The control the proposal demands: a gate that scores no better than this
    one is not reading the evidence, it is reading the question. Same model,
    same three label words, same next-token read-out -- the only difference is
    that no retrieved passage is in the prompt, so whatever signal it carries
    comes from the question's own phrasing and the model's prior about the
    subject.
    """
    return (
        f"Question: {question}\n\n"
        "Do the course materials fully, partially, or not support an answer? "
        "Reply with exactly one word."
    )


def label_token_ids(tokenizer, labels=LABELS):
    """Every single-token surface form of each label, case- and space-variant.

    A label the tokenizer always splits into more than one token contributes
    no id here and is silently excluded from that label's probability mass --
    harmless for 'full'/'partial'/'no', which are single BPE tokens in Qwen's
    vocabulary in every variant tried below, but worth checking explicitly
    rather than assuming it.
    """
    ids = {label: set() for label in labels}
    for label in labels:
        for surface in (label, label.capitalize(), label.upper()):
            for prefixed in (surface, " " + surface):
                token_ids = tokenizer.encode(prefixed, add_special_tokens=False)
                if len(token_ids) == 1:
                    ids[label].add(token_ids[0])
    return ids


class Judge:
    """Wraps an already-loaded local Generator; refuses an API backend.

    The judge needs the next-token logit distribution, which an
    OpenAI-compatible chat completions endpoint does not expose.
    """

    def __init__(self, generator):
        if not hasattr(generator, "model"):
            raise RuntimeError(
                "G3 needs a local generator: logits are not available over an API backend"
            )
        self.generator = generator
        self.label_ids = label_token_ids(generator.tokenizer)

    def score(self, question, hits):
        return self._score(JUDGE_SYSTEM_PROMPT, build_judge_prompt(question, hits))

    def score_query_only(self, question):
        """G0: the same read-out with the evidence taken out of the prompt."""
        return self._score(G0_SYSTEM_PROMPT, build_g0_prompt(question))

    def _score(self, system_prompt, user_prompt):
        import torch

        tokenizer = self.generator.tokenizer
        model = self.generator.model
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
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
        score = mass["full"] + 0.5 * mass["partial"]
        return score, mass


def run_g3(run, generator):
    """G3 over a persisted retrieval run: one forward pass per query."""
    print("arm G3 (LLM self-judge, same model as B2)...")
    judge = Judge(generator)
    rows = []
    for index, item in enumerate(run, start=1):
        score, mass = judge.score(item["question"], item["hits"])
        rows.append(
            {
                "query_id": item["query_id"],
                "question": item["question"],
                "arm": "G3",
                "score": score,
                "p_full": mass["full"],
                "p_partial": mass["partial"],
                "p_no": mass["no"],
            }
        )
        if index % 25 == 0 or index == len(run):
            print(f"  [{index}/{len(run)}]")
    print(f"G3: {len(rows)} queries scored")
    return rows


def run_g0(run, generator):
    """G0 over a persisted retrieval run: the query-only control.

    Retriever-independent by construction -- no passage enters the prompt --
    so one file serves every retriever, and the protocol reads the same
    scores whichever run it is joining. That is the point of the control: if
    a gate cannot beat a score computed without looking at the evidence, it
    is not using the evidence.
    """
    print("control G0 (query only, no passages in the prompt)...")
    judge = Judge(generator)
    rows = []
    for index, item in enumerate(run, start=1):
        score, mass = judge.score_query_only(item["question"])
        rows.append(
            {
                "query_id": item["query_id"],
                "question": item["question"],
                "arm": "G0",
                "score": score,
                "p_full": mass["full"],
                "p_partial": mass["partial"],
                "p_no": mass["no"],
            }
        )
        if index % 25 == 0 or index == len(run):
            print(f"  [{index}/{len(run)}]")
    print(f"G0: {len(rows)} queries scored")
    return rows
