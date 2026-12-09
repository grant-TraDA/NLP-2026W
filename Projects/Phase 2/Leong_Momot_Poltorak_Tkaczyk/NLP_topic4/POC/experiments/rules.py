"""S1. Conservative rules for eight reporting details in the visible PDF."""
import re

from limitations import recognize

QUESTIONS = {
    "L": "Did the paper describe the limitations of its work?",
    "D": "Did the paper cite the creators of the artifacts it used?",
    "E": "Did the paper discuss the experimental setup, including hyperparameter search and the best-found values?",
    "H": "Did the paper report the full text of the instructions given to participants?",
}

DETAILS = {
    "L-a": "Dedicated Limitations section or numbered Limitation heading.",
    "L-b": "A concrete limitation of this paper's own data, method, evaluation, or scope.",
    "D-a": "Identifiable source or citation for each reused central dataset.",
    "D-b": "Identifiable source or citation for each reused central pretrained model.",
    "E-a": "Data split and training or inference procedure for each main experiment.",
    "E-b": "Hyperparameter search procedure or an explicit statement that no search was performed.",
    "E-c": "Final hyperparameter or decoding values for each main experiment.",
    "H-a": "Full participant-facing instructions for each new human study or annotation task.",
}

# Pair attribution and setup signals within sentences for stronger local evidence.
CITATION = r"(?:\[[\d, –-]+\]|\b[A-Z][\w-]+(?:\s+et al\.)?,?\s*\(?20\d\d\b|https?://\S+)"
DATA = r"\b(?:dataset|corpus|benchmark|training data)\b"
MODEL = r"\b(?:pre[- ]?trained|checkpoint|model weights|base model|model release)\b"
SPLIT = r"\b(?:splits?|held[- ]out|cross[- ]validation|training set|test set|development set|train/dev/test)\b"
PROCEDURE = r"\b(?:train(?:ed|ing)|fine[- ]?tun(?:ed|ing)|infer(?:ence|red)|prompt(?:ed|ing)|evaluat(?:ed|ion))\b"
PARAMETER = r"(?:learning rate|batch size|epochs?|temperature|top[- ]?[pk]|beam (?:size|width)|weight decay|max(?:imum)? (?:new )?tokens)"
SEARCH = r"(?:hyper[- ]?parameters?(?:\s+(?:search|tuning|optimization))?|grid search|random search|bayesian optimization|parameter sweep|tuning)"
NO_SEARCH = rf"\b(?:no|without(?: any)?|did not (?:perform|run|conduct|use|do|tune|search(?: over)?)|do not (?:perform|tune|search(?: over)?))\s+(?:any\s+)?(?:additional\s+)?{SEARCH}\b|\b{SEARCH}\s+(?:was |were )?not (?:performed|run|conducted|tuned)\b"
SEARCH_ACTION = r"\b(?:searched|swept|tuned|grid search|random search|bayesian optimization|sweep|trials)\b"
VALUE = rf"\b{PARAMETER}\s*(?:(?:of|was|were|is|set to|at|to)\s+|[:=]\s*)?[-+]?\d"
HUMANS = r"\b(?:annotators?|participants?|crowdworkers?|human raters?|human evaluators?)\b"
INSTRUCTIONS = r"\b(?:instructions?|guidelines?|questionnaire|task prompt|annotation manual)\b"
TASK_DIRECTIVE = r"\b(?:you (?:must|should|will|are asked to)|please (?:read|select|rate|answer|label)|select (?:one|the)|rate (?:each|the))\b"
NO_HUMAN_STUDY = r"\bwe did not (?:conduct|perform|run|use) (?:any )?(?:new )?human (?:studies|evaluation|annotation)\b"
REPORTED_TASK = (
    rf"{HUMANS}\s+(?:(?:were|are|had to)\s+)?(?:asked|instructed|required|"
    r"assign(?:ed)?|review(?:ed)?|rate(?:d)?|label(?:ed)?|select(?:ed)?|pass)\b"
)
OWN = r"\b(?:we|our|this (?:study|work|paper|approach|method|dataset|evaluation))\b"
LIMIT = (
    r"\b(?:limited to|restricted to|(?:does|do|did) not (?:cover|support|generalize|apply|evaluate|test|"
    r"consider)|cannot (?:generalize|extend|handle|cover|process|be (?:applied|extended))|"
    r"fails? to (?:generalize|handle|capture)|less effective|struggles? (?:with|to))\b"
)
ONLY_SCOPE = (
    r"\bonly\s+(?:evaluat\w*|test\w*|cover\w*|consider\w*|includ\w*|support\w*)\b|"
    r"\b(?:conducted|evaluated|tested|focused|trained)\b.{0,45}\bonly\b"
)
DIMENSION = r"\b(?:data(?:set)?s?|language[s]?|english|domains?|model[s]?|experiment[s]?|evaluation|training|tasks?|examples?|sample[s]?|resources?|memory|compute|context|scope|coverage|method|approach|generaliz\w*|performance)\b"


def has(pattern, text):
    return re.search(pattern, text, re.I) is not None


def signal(detail, passage):
    text = passage.normalized
    section = passage.section.casefold()
    if detail == "L-a":
        if passage.kind == "heading" and section in {"limitation", "limitations"}:
            return "PRESENT", "dedicated_heading"
        return None
    if passage.kind in {"heading", "references"}:
        return None

    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
        if detail == "L-b" and has(OWN, sentence) and has(DIMENSION, sentence):
            if has(LIMIT, sentence) or (has(ONLY_SCOPE, sentence) and not has(r"\bnot only\b", sentence)):
                return "PRESENT", "own_work_scope_or_failure"
        if detail in {"D-a", "D-b"}:
            artifact = DATA if detail == "D-a" else MODEL
            if has(artifact, sentence) and re.search(CITATION, sentence):
                return "PARTIAL", "artifact_and_citation_candidate"
        if detail == "E-a" and has(SPLIT, sentence) and has(PROCEDURE, sentence):
            return "PARTIAL", "split_and_procedure_candidate"
        if detail == "E-b" and has(NO_SEARCH, sentence):
            return "PRESENT", "explicit_no_search"
        if detail == "E-b" and has(SEARCH_ACTION, sentence) and has(SEARCH + "|" + PARAMETER, sentence):
            if has(r"\b(?:we|our|performed|conducted|used)\b", sentence) and not has(
                r"\b(?:future work|could|plan to|will)\b", sentence
            ):
                return "PRESENT", "search_procedure_candidate"
        if detail == "E-c" and has(VALUE, sentence):
            return "PARTIAL", "parameter_value_candidate"
        if detail == "H-a" and has(NO_HUMAN_STUDY, sentence):
            return "NOT_APPLICABLE", "explicit_no_human_study"
        if detail == "H-a" and has(INSTRUCTIONS, sentence) and has(TASK_DIRECTIVE, text):
            if has(HUMANS, text) or has(r"instructions?|guidelines?", section):
                return "PARTIAL", "instruction_text_candidate"
        if detail == "H-a" and has(REPORTED_TASK, sentence):
            return "PARTIAL", "participant_task_summary_candidate"
        if detail == "H-a" and has(INSTRUCTIONS, sentence) and has(HUMANS, sentence):
            return "PARTIAL", "study_and_instruction_mention"
    return None


def collect_hits(passages, *, include_legacy_lb=True):
    """Keep the raw, ordered rule matches for each reporting detail."""
    hits = {}
    for detail in DETAILS:
        if detail == "L-b" and not include_legacy_lb:
            hits[detail] = []
            continue
        signals = []
        for passage in passages:
            match = signal(detail, passage)
            if match:
                status, reason = match
                signals.append({"status": status, "reason": reason, "passage_id": passage.passage_id,
                                "section": passage.section})
        hits[detail] = signals
    return hits


def summarize_details(hits, limit=3):
    """Reduce passage hits to one status per detail and retain evidence locators."""
    details = {}
    for detail, signals in hits.items():
        status = "UNCLEAR"
        if any(hit["status"] == "PRESENT" for hit in signals):
            status = "PRESENT"
        elif {hit["status"] for hit in signals} == {"NOT_APPLICABLE"}:
            status = "NOT_APPLICABLE"
        elif all(hit["status"] == "PARTIAL" for hit in signals) and signals:
            status = "PARTIAL"
        elif detail == "L-a":
            status = "NOT_DETECTED"
        ranked = sorted(signals, key=lambda hit: (
            hit["status"] != "PRESENT", hit["reason"] == "study_and_instruction_mention",
            hit["section"].casefold() not in {"limitation", "limitations"} if detail == "L-b" else False,
        ))
        details[detail] = {"status": status, "evidence": [
            {key: value for key, value in hit.items() if key != "section"} for hit in ranked[:limit]
        ], "hit_count": len(signals)}
    return details


def classify_criteria(details):
    """Convert detail statuses to conservative criterion labels."""
    criteria = {}
    for criterion in QUESTIONS:
        entries = [entry for key, entry in details.items() if key.startswith(criterion + "-")]
        states = {entry["status"] for entry in entries}
        if criterion == "L" and states == {"PRESENT"}:
            criteria[criterion] = "COMPLETE"
        elif criterion == "L" and "PRESENT" in states:
            criteria[criterion] = "PARTIAL"
        elif states == {"NOT_APPLICABLE"}:
            criteria[criterion] = "NOT_APPLICABLE"
        else:
            criteria[criterion] = "UNCLEAR"
    return criteria


def classical(passages, limit=3, *, sentences=None):
    hits = collect_hits(passages, include_legacy_lb=sentences is None)
    if sentences is not None:
        for row in sentences:
            if row["label"] == "LIMITATION":
                hits["L-b"].append({
                    "status": "PRESENT", "reason": "specific_self_acknowledged_limitation",
                    "passage_id": row["sentence_id"], "sentence_id": row["sentence_id"],
                    "rule_ids": row["rule_ids"], "section": row["section"],
                })
    details = summarize_details(hits, limit)
    result = {"details": details, "criteria": classify_criteria(details)}
    if sentences is not None:
        result["sentences"] = sentences
    return result


def classical_document(document, limit=3, *, lb_disabled=()):
    """Run S1 over the shared document and preserve the existing evidence report."""
    sentences = list(recognize(document, disabled=lb_disabled)) if document.parser is not None else None
    result = classical(document.passages, limit, sentences=sentences)
    if sentences is not None:
        result["entity_registry"] = document.entity_registry
    return result
