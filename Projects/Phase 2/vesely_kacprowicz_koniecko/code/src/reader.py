"""G2: a small extractive reader as the sufficiency gate (proposal Table 1).

DeBERTa-v3-base fine-tuned on SQuAD 2.0 (`deepset/deberta-v3-base-squad2`,
184M parameters) reads each of the shared top-k passages independently. Its
score is the standard SQuAD 2.0 no-answer margin: the best-scoring answer
span's logit sum, minus the logit sum of the model's own null-answer
candidate (position 0 of the encoded sequence, which SQuAD 2.0 fine-tuning
trains to win exactly when the passage does not support an answer). A
query's G2 score is the best margin over its top-k passages -- Table 1's
"best-span minus no-answer margin".

This reader never generates text; a forward pass is a pure function of the
model weights, the question and the passage, so there is no seed and no GPU
budget to report for it, unlike B2 and G3.

Run inside main.py: python main.py --arms g2
"""

import config


class Reader:
    """DeBERTa-v3-base SQuAD 2.0 reader (proposal Table 1, arm G2)."""

    def __init__(self, model_name=None, device=None, max_seq_len=None, max_answer_len=None):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.model_name = model_name or config.READER_MODEL
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_seq_len = max_seq_len or config.READER_MAX_SEQ_LEN
        self.max_answer_len = max_answer_len or config.READER_MAX_ANSWER_LEN
        print(f"loading {self.model_name} ({self.device})...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    def score_passage(self, question, passage_text):
        """(margin, answer_text) for the single best span in one passage.

        margin = best_span_logit_sum - null_logit_sum; positive means the
        reader prefers extracting an answer over declaring the passage
        insufficient.
        """
        import torch

        inputs = self.tokenizer(
            question,
            passage_text,
            truncation="only_second",
            max_length=self.max_seq_len,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = inputs.pop("offset_mapping")[0].tolist()
        sequence_ids = inputs.sequence_ids(0)
        inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        start = outputs.start_logits[0].to("cpu")
        end = outputs.end_logits[0].to("cpu")

        context = [i for i, sid in enumerate(sequence_ids) if sid == 1]
        if not context:
            return float("-inf"), ""

        null_score = float(start[0] + end[0])
        best_score, best_span = float("-inf"), (context[0], context[0])
        context_end = context[-1]
        for i in context:
            limit = min(i + self.max_answer_len, context_end + 1)
            for j in range(i, limit):
                score = float(start[i] + end[j])
                if score > best_score:
                    best_score, best_span = score, (i, j)

        i, j = best_span
        char_start, char_end = offsets[i][0], offsets[j][1]
        return best_score - null_score, passage_text[char_start:char_end]


def run_g2(run, reader, top_k=None):
    """G2 over a persisted retrieval run: best span margin among the top-k."""
    print("arm G2 (small reader, best span vs. no-answer margin)...")
    rows = []
    for index, item in enumerate(run, start=1):
        hits = item["hits"][: top_k or len(item["hits"])]
        best_margin, best_rank, best_answer = float("-inf"), None, ""
        for hit in hits:
            margin, answer = reader.score_passage(item["question"], hit["text"])
            if margin > best_margin:
                best_margin, best_rank, best_answer = margin, hit["rank"], answer
        rows.append(
            {
                "query_id": item["query_id"],
                "question": item["question"],
                "arm": "G2",
                "score": best_margin,
                "best_rank": best_rank,
                "best_answer": best_answer,
            }
        )
        if index % 25 == 0 or index == len(run):
            print(f"  [{index}/{len(run)}]")
    print(f"G2: {len(rows)} queries scored")
    return rows
