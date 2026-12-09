"""Experimental-setup evidence from S1 facts and their existing sentence spans."""
import re

import attribution as tm
from methodology import VALUE

MODES = {
    "FINE_TUNING": re.compile(r"\bfine[- ]?tun\w*\b", re.I),
    "ZERO_SHOT": re.compile(r"\bzero[- ]shot\b", re.I),
    "FEW_SHOT": re.compile(r"\b(?:few|one|\d+)[- ]shot\b", re.I),
    "CROSS_VALIDATION": re.compile(r"\b(?:cross[- ]validation|\d+[- ]fold)\b", re.I),
}
SPLIT = re.compile(
    r"\b(?:splits?|partition\w*|held[- ]out|cross[- ]validation|\d+[- ]fold|"
    r"(?:train(?:ing)?|validation|dev(?:elopment)?|test)\s+(?:set|split)s?|train/dev/test)\b", re.I
)
SPLIT_SPECIFICS = re.compile(
    r"\b(?:held[- ]out|cross[- ]validation|\d+[- ]fold|train/dev/test|"
    r"(?:train(?:ing)?|validation|dev(?:elopment)?|test)\s+(?:set|split)s?|"
    r"(?:standard|official|original)\b.{0,55}\bsplits?)\b|\d+\s*%", re.I
)
SEARCH = re.compile(r"\b(?:grid search|random(?:ized)? search|bayesian (?:search|optimization)|"
                    r"(?:parameter )?sweep|hyper[- ]?parameter (?:search|tun\w*)|tun\w*\s+hyperparameters)\b", re.I)
SEARCH_PROCEDURE = re.compile(
    r"\b(?:grid search|random(?:ized)? search|bayesian (?:search|optimization)|"
    r"(?:parameter )?sweep|search(?:ed|ing)? over|optuna|over \d+ trials|"
    r"tun\w* .{0,55}\b(?:using|on) (?:the )?(?:validation|development) set)\b", re.I
)
NO_SEARCH = re.compile(r"\b(?:no|without(?: any)?)\s+(?:hyper[- ]?parameter\s+)?(?:tuning|search)\b|"
                       r"\b(?:did|do) not\s+(?:tune|perform (?:any )?(?:hyper[- ]?parameter )?(?:tuning|search))\b",
                       re.I)
ALL_RUNS = re.compile(r"\b(?:(?:all|every|each|any|both) (?:our |the )?(?:models?|experiments?|runs?|systems?)|"
                      r"throughout (?:the|this|our) (?:study|paper)|across (?:the|this|our) (?:study|paper))\b", re.I)
LOCAL_BASELINE = re.compile(r"\b(?:for|on|of) (?:the |our )?baseline\b", re.I)
LOCAL_FOR = re.compile(r"\b(?i:for (?:the |our )?)(?:baseline\w*|[A-Z][\w.-]+)(?=[\s,.:)]|$)")
OVERRIDE = re.compile(r"\b(?:instead|except|with the exception of|whereas)\b", re.I)
DEFAULT = re.compile(r"\bdefaults?\b", re.I)
VERSION = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9./_-]*|transformers|torch|scikit-learn)"
    r"(?:\s+(?:(?i:version)\s+|v\s*)?|[=@-])\d+(?:\.\d+)+(?:[\w.-]+)?\b"
    r"|\b[A-Z][\w./-]*\s+(?i:release|revision|commit|version)\s+[\w.-]+"
)
PARAMETERS = {
    "learning_rate": r"learning rates?",
    "batch_size": r"batch sizes?",
    "epochs": r"(?:number of )?epochs?",
    "optimizer": r"optimi[sz]ers?",
    "temperature": r"temperatures?",
    "max_tokens": r"max(?:imum)? (?:new )?tokens",
    "top_p": r"top[- ]?p",
    "top_k": r"top[- ]?k",
    "beam_size": r"beam (?:size|width)",
    "weight_decay": r"weight decay",
    "decoding": r"decoding (?:strategy|method|scheme|settings?)",
    "prompt": r"prompt(?:ing)? (?:template|format)|prompts?",
}
PARAMETER = re.compile(r"\b(?:" + "|".join(f"(?P<{key}>{pattern})" for key, pattern in PARAMETERS.items()) + r")\b", re.I)
OPTIMIZER_VALUE = re.compile(r"\b(?:AdamW|Adam|SGD|AdaGrad|Adafactor|RMSProp|Adadelta|LAMB)\b", re.I)
DECODING_VALUE = re.compile(r"\b(?:greedy(?: decoding| search)?|beam search|nucleus sampling|"
                            r"top[- ]k sampling|deterministic decoding|sampling)\b", re.I)
ASSIGN_VALUE = re.compile(r"^\s*(?:(?:of|was|were|is|set to|to|at|as)\s+|[:=]\s*)?(" + VALUE.pattern + r")")
PROMPT_TEXT = re.compile(r'\b(?:prompt|template)\s*[:=]?\s*(?:was\s+|as\s+)?[“"]([^”"]+)[”"]', re.I)
SEARCH_PARAMETER = re.compile(r"\b(?:tune|search over)\s+(?:only\s+)?(?:the\s+)?"
                              r"(?:learning rate|temperature|batch size|beam (?:size|width))\b", re.I)
ACTIONS = {"TRAIN", "EVALUATE", "INFERENCE", "SPLIT", "TUNE", "USE", "SET", "INSTRUCT"}


def modes(text, action):
    result = [name for name, cue in MODES.items() if cue.search(text)]
    if action == "TRAIN" and "FINE_TUNING" not in result:
        result.append("TRAINING")
    if action == "INFERENCE" or set(result) & {"ZERO_SHOT", "FEW_SHOT"}:
        result.append("INFERENCE")
    return result


def confirmed(fact):
    return fact["actor"] == tm.CURRENT and fact["modality"] == "ASSERTED" and fact["polarity"] == "AFFIRMED"


def record(row, fact, kind, state, text, **fields):
    scope = fact.get("scope", {})
    return {"id": f"{fact['fact_id']}:{kind}:{fields.get('parameter', state)}", "kind": kind, "state": state,
            "sentence_id": row.sentence_id, "fact_id": fact["fact_id"], "section": row.section,
            "paragraph_id": row.paragraph_id, "text": text, "actor": fact["actor"], "spans": fact["spans"],
            "scope": scope, "evidence_ids": fact.get("evidence_ids", [row.sentence_id]),
            "explicit_group": bool(ALL_RUNS.search(text)),
            "override": bool(scope.get("override") or OVERRIDE.search(text)), **fields}


def clause_text(row, fact, peers):
    """Use a full sentence for one action and keep competing actions local."""
    if len(peers) == 1:
        return row.raw_text
    starts = sorted({item["predicate"]["start"] for item in peers})
    position = starts.index(fact["predicate"]["start"])

    def boundary(previous, following):
        gap = row.raw_text[previous:following]
        splits = list(re.finditer(r"[;.!?]\s+(?=(?:For|for|We|we|Whereas|whereas)\b)", gap))
        return previous + splits[-1].end() if splits else following

    left = boundary(starts[position - 1], starts[position]) if position else 0
    right = boundary(starts[position], starts[position + 1]) if position + 1 < len(starts) else len(row.raw_text)
    return row.raw_text[left:right]


def setting_candidates(text, fact, fact_by_id):
    values = {}
    parameters = list(PARAMETER.finditer(text))
    for index, parameter in enumerate(parameters):
        key = parameter.lastgroup
        end = parameters[index + 1].start() if index + 1 < len(parameters) else len(text)
        tail = text[parameter.end():end]
        if match := ASSIGN_VALUE.match(tail):
            values[key] = [match[1]]
        elif DEFAULT.search(text):
            values[key] = []
    if match := OPTIMIZER_VALUE.search(text):
        values["optimizer"] = [match[0]]
    if match := DECODING_VALUE.search(text):
        values["decoding"] = [match[0]]
    if match := PROMPT_TEXT.search(text):
        values["prompt"] = [match[1]]
    if fact["setting_status"] == "TRIED" and parameters and fact["setting_values"]:
        values[parameters[0].lastgroup] = fact["setting_values"]
    if linked := fact_by_id.get(fact["setting_source_fact_id"]):
        label = next((PARAMETER.search(arg["text"]) for arg in linked["arguments"] if arg["role"] == "parameter"), None)
        if label and fact["setting_values"]:
            values[label.lastgroup] = fact["setting_values"]
    return values


def observations(row, peers, fact_by_id):
    for fact in peers:
        action = fact["action"]
        if action not in ACTIONS or fact["modality"] != "ASSERTED":
            continue
        if action == "INSTRUCT" and fact.get("audience") != "MODEL":
            continue
        text = clause_text(row, fact, peers)
        positive = fact["polarity"] == "AFFIRMED"
        actual = confirmed(fact)
        passive_split = action == "SPLIT" and fact["actor"] == tm.UNKNOWN and fact["voice"] == "PASSIVE"
        # An agentless corpus split can be considered by the linker in the same paragraph.
        if positive and (actual or passive_split) and SPLIT.search(text) and (
            action in {"TRAIN", "EVALUATE", "INFERENCE", "SPLIT", "USE"} and not SEARCH_PROCEDURE.search(text)
        ):
            state = "SUPPORTED" if SPLIT_SPECIFICS.search(text) else "MENTION"
            yield record(row, fact, "split", state, text)
        if actual and (action in {"TRAIN", "INFERENCE"} or action == "EVALUATE" and any(
            MODES[key].search(text) for key in ("ZERO_SHOT", "FEW_SHOT")
        )):
            yield record(row, fact, "procedure", "SUPPORTED", text, modes=modes(text, action))
        explicit_document = (fact["scope"]["level"] == "DOCUMENT" or ALL_RUNS.search(text))
        can_attribute_no = (fact["actor"] == tm.CURRENT or explicit_document and fact["actor"] == tm.UNKNOWN)
        if can_attribute_no and (action == "TUNE" and not positive or NO_SEARCH.search(text)):
            narrow = SEARCH_PARAMETER.search(text) or not positive and SEARCH_PROCEDURE.search(text)
            yield record(row, fact, "search", "MENTION" if narrow else "NO_SEARCH", text)
        elif actual and (action == "TUNE" or SEARCH.search(text)):
            state = "PROCEDURE" if SEARCH_PROCEDURE.search(text) else "MENTION"
            yield record(row, fact, "search", state, text)
        group_setting = (action == "USE" and fact["actor"] == tm.UNKNOWN and positive
                         and fact["scope"]["level"] == "GROUP" and ALL_RUNS.search(text))
        if not (actual or group_setting) or action not in {"SET", "USE", "TRAIN", "INFERENCE", "EVALUATE", "INSTRUCT"}:
            continue
        if action == "EVALUATE" and not re.search(r"\b(?:using|with|at|set to)\b", text, re.I):
            continue
        values = setting_candidates(text, fact, fact_by_id)
        if DEFAULT.search(text) and not values:
            values["unspecified_defaults"] = []
        for key, values_for_key in values.items():
            state = "TRIED" if fact["setting_status"] == "TRIED" else "SELECTED"
            version = None
            if DEFAULT.search(text):
                version = VERSION.search(text)
                state = "DEFAULT_IDENTIFIABLE" if version and key != "unspecified_defaults" else "DEFAULT_UNIDENTIFIED"
            yield record(row, fact, "setting", state, text, parameter=key, values=values_for_key,
                         implementation=version[0] if version else None)
