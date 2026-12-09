"""Run small controlled checks with known labels and passage locations."""
import argparse
import json
from pathlib import Path

from document import document_passages
from llm import evidence_prompt, grounded_prompt, plain_prompt, validate_answer
from retrieval import MiniLM, retrieve
from rules import classical


def passages(texts):
    return list(document_passages([
        {"pdf_page": index, "text": text} for index, text in enumerate(texts, 1)
    ]))


def check_case(text, expected):
    result = classical(passages([text]))["details"]
    actual = {detail: result[detail]["status"] for detail in expected}
    if expected != actual:
        raise AssertionError(f"{text!r}: expected {expected}, got {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-model-dir", type=Path)
    args = parser.parse_args()
    limitation = "Our experiments were conducted only on English datasets."
    final_settings = "We set the learning rate to 0.0001."
    cases = [
        ("7 Limitation\n" + limitation, {"L-a": "PRESENT", "L-b": "PRESENT"}),
        (limitation, {"L-a": "NOT_DETECTED", "L-b": "PRESENT"}),
        ("7 Limitation\nFuture work could improve existing models.", {"L-a": "PRESENT", "L-b": "UNCLEAR"}),
        ("Related Work\nExisting methods fail to generalize to unseen languages.", {"L-b": "UNCLEAR"}),
        ("In decoding, we only use tokens from the chosen language model.", {"L-b": "UNCLEAR"}),
        (final_settings + " We did not perform hyperparameter tuning.", {"E-b": "PRESENT", "E-c": "PARTIAL"}),
        (final_settings, {"E-b": "UNCLEAR", "E-c": "PARTIAL"}),
        ("We will use grid search in future work. " + final_settings, {"E-b": "UNCLEAR", "E-c": "PARTIAL"}),
        ("We used grid search to choose the learning rate from three values.", {"E-b": "PRESENT"}),
        ("We did not conduct any human evaluation.", {"H-a": "NOT_APPLICABLE"}),
        ("Annotators were asked to review 100 predictions.", {"H-a": "PARTIAL"}),
    ]
    for text, expected in cases:
        check_case(text, expected)

    controlled = passages([
        "Related Work\nThe survey lists evaluation scope and domains tested by competing methods.",
        "The conclusions from our experiments cannot be extended beyond English.",
        "Appendix A\nThe appendix lists extended acknowledgments.",
    ])
    encoder = MiniLM(args.dense_model_dir) if args.dense_model_dir else None
    ranked = retrieve(controlled, top_k=3, encoder=encoder)
    index = {passage.passage_id: passage for passage in controlled}
    retrieval_ranks = {
        method: next((rank for rank, hit in enumerate(details["L-b"], 1)
                      if index[hit["passage_id"]].page == 2), None)
        for method, details in ranked.items()
    }

    prompt, allowed = grounded_prompt("L", ranked["bm25"], index)
    valid_id = ranked["bm25"]["L-b"][0]["passage_id"]
    assert valid_id in prompt
    assert validate_answer(json.dumps({"label": "PARTIAL", "evidence": {"L-b": [valid_id]}}),
                           allowed)["label"] == "PARTIAL"
    try:
        validate_answer('{"label":"COMPLETE","evidence":{"L-b":["invented"]}}', allowed)
    except ValueError:
        pass
    else:
        raise AssertionError("Invented evidence ID was accepted")
    assert plain_prompt("L", "sample text").endswith("<PAPER>\nsample text\n</PAPER>")
    full_prompt, full_allowed = evidence_prompt("L", index)
    assert full_prompt.split("\n\n", 1)[0] == prompt.split("\n\n", 1)[0]
    assert all(f"[{key} |" in full_prompt for key in index)
    assert full_allowed == {"L-a": set(index), "L-b": set(index)}
    rule_result = classical(passages([final_settings]))
    assert rule_result["details"]["E-c"]["evidence"]
    assert rule_result["criteria"]["E"] == "UNCLEAR"
    print(json.dumps({
        "rule_cases_passed": len(cases),
        "prompt_and_locator_checks": "passed",
        "illustrative_l_b_evidence_rank": retrieval_ranks,
    }, indent=2))


if __name__ == "__main__":
    main()
