"""Experimental H-a audit over shared methodology facts and the masked PDF."""
from collections import defaultdict
import re

import attribution as tm
from experiment_evidence import clause_text
from instruction_evidence import (AUDIENCE_HUMAN, AUDIENCE_MODEL, collect_materials, material_reference,
                                  study_labels, topic)
from methodology import actor_for, assertion, located

ACTS = {"ANNOTATE", "EVALUATE", "INSTRUCT", "USE"}
EVAL_HUMAN = re.compile(r"\b(?:human (?:evaluation|judg(?:e)?ment|rating|assessment|raters?)|"
                        r"manual(?:ly)? (?:evaluat\w*|rat\w*|assess\w*|scor\w*|review\w*))\b", re.I)
EVAL_TASK = re.compile(r"\b(?:rat(?:e|ed|ing)|evaluat\w*|judg\w*|scor\w*|rank\w*|compar\w*|review\w*)\b", re.I)
ANNOTATE_TASK = re.compile(r"\b(?:annotat\w*|label\w*)\b", re.I)
REUSED = re.compile(r"\b(?:(?:previously|already|pre[- ]?|existing)\s*annotat\w*|"
                    r"(?:existing|public|published)\s+(?:human[- ]?)?annotat\w*|"
                    r"existing (?:labels|annotations)|original annotators)\b", re.I)
AUTOMATED = re.compile(r"\b(?:automated|automatic(?:ally)?|LLM[- ]as[- ]a[- ]judge|"
                       r"model[- ]based (?:evaluation|annotation))\b", re.I)
BY_MODEL = re.compile(r"\b(?:by|using|with)\s+(?:an? |the )?(?:LLMs?|GPT[-\w.]*|language models?|"
                      r"model judges?|chatbots?|automated judges?)\b", re.I)
RECRUITMENT = re.compile(r"\brecruit\w*\b", re.I)
EXTERNAL_ANNOTATORS = re.compile(r"\b(?:external|outside|third[- ]party|independent|crowdsourced)\s+"
                                 r"(?:annotators?|participants?|raters?|workers?)\b", re.I)
ARTICLE_FRAME = re.compile(r"\b(?:in|throughout|across) (?:this|the (?:present|current)|our) "
                            r"(?:study|work|research|paper|article)\b|\bin any (?:experiment|study)\b", re.I)
LOCAL_FRAME = re.compile(r"\b(?:baseline|ablation)\b|\b(?:for|on) (?:the |our )?"
                          r"(?:[A-Z][\w/-]+|(?:first|second|one|this) (?:model|experiment|task|subset))\b")
ABSENCE_VERB = re.compile(r"\b(?:we (?:did|do) not\s+(?:conduct|perform|run|use|involve|recruit|collect|"
                          r"carry out|engage|include)|(?:no|without (?:any)?))\b", re.I)
HUMAN_DOMAIN = re.compile(
    r"\b(?:human (?:participants?|studies|research|evaluation|annotation|annotators?|subjects?|raters?)"
    r"|(?:studies|experiments|research) (?:involving|with) (?:any )?(?:human (?:subjects|participants)|people)"
    r"|humans|annotators?|crowdworkers?|participant studies|people)\b", re.I
)
NO_HUMAN_ALL = re.compile(r"\b(?:human (?:participants?|studies|research|subjects?)|human involvement|"
                          r"(?:studies|experiments|research) (?:involving|with) (?:any )?"
                          r"(?:human (?:subjects|participants)|people)|humans|participant studies)\b", re.I)
ACTIONS_SURVEY = {"survey", "interview", "recruit", "administer", "complete", "conduct", "run", "distribute", "fill"}
SURVEY = re.compile(r"\b(?:survey|questionnaire|interviews?|participant study|user study)\b", re.I)
ROLE_AUTHOR = re.compile(r"\b(?:we|(?:co[- ]?)?authors?)\b", re.I)
GROUP_WORDS = re.compile(r"\b(?:another|second|separate|additional|different|independent)\s+"
                         r"(?:study|survey|evaluation|annotation|task|group|panel)\b", re.I)
PRIOR_STUDY = re.compile(r"\b(?:previous|earlier|prior|published)\s+(?:studies|study|work|research)\b", re.I)
ORIGINAL_DATA = re.compile(r"\b(?:original|previously released|pre[- ]existing|published)\s+"
                          r"(?:training |test )?(?:datasets?|corpus|data)\b", re.I)
TASK_DESCRIPTION = re.compile(r"\b(?:on (?:a|the) [\w -]{0,30}scale|(?:positive|correct) or "
                              r"(?:negative|incorrect)|for factuality|(?:using|according to) the criteria)\b", re.I)


def negative_scope(row, peers):
    text = " ".join(row.raw_text.split())
    if not ABSENCE_VERB.search(text) or not (HUMAN_DOMAIN.search(text) or EXTERNAL_ANNOTATORS.search(text)):
        return None
    match = ABSENCE_VERB.search(text)
    if not match[0].lower().startswith("we"):
        tail = text[match.end():].lstrip()
        if not (HUMAN_DOMAIN.match(tail) or EXTERNAL_ANNOTATORS.match(tail)):
            return None
    clause = re.split(r"\b(?:but|however|whereas)\b|;", text[match.start():], maxsplit=1, flags=re.I)[0]
    if not (HUMAN_DOMAIN.search(clause) or EXTERNAL_ANNOTATORS.search(clause)):
        return None
    relevant = [fact for fact in peers if fact["polarity"] == "NEGATED" and fact["action"] in ACTS]
    if relevant and not any(fact["actor"] != tm.EXTERNAL and fact["modality"] == "ASSERTED" for fact in relevant):
        return None
    if tm.BACKGROUND_SECTION.search(row.section) or tm.OUR_PRIOR.search(clause):
        return None
    external = bool(EXTERNAL_ANNOTATORS.search(clause))
    targeted = any(item["kind"] in {"MODEL", "DATASET", "EXPERIMENT", "TASK", "TARGET"}
                   for fact in relevant for item in fact["scope"]["targets"])
    labels = study_labels(clause)
    if external:
        scope = "EXTERNAL_ANNOTATORS_ONLY"
    elif RECRUITMENT.search(clause):
        scope = "RECRUITMENT_ONLY"
    elif LOCAL_FRAME.search(clause) or targeted or labels:
        scope = "LOCAL"
    elif ARTICLE_FRAME.search(text) or re.match(r"^(?:We (?:did|do) not|No)\b", text, re.I):
        scope = "DOCUMENT"
    else:
        scope = "UNRESOLVED"
    return {
        "sentence_id": row.sentence_id, "scope": scope, "study_labels": labels,
        "covers_all_human_studies": scope == "DOCUMENT" and bool(NO_HUMAN_ALL.search(clause)),
        "fact_ids": [fact["fact_id"] for fact in relevant], "spans": [vars(span) for span in row.sources],
        "rule_id": "H_EXPLICIT_NEGATIVE_DECLARATION",
    }


def survey_frames(row):
    """Cover recruitment and questionnaires absent from the shared action vocabulary."""
    if not SURVEY.search(row.raw_text):
        return
    for token in row.span:
        if token.pos_ != "VERB" or token.lemma_ not in ACTIONS_SURVEY:
            continue
        arguments = list(tm.arguments(token))
        clauses = [tm.phrase(arg) for arg in arguments]
        if token.lemma_ != "survey" and not any(SURVEY.search(clause) for clause in clauses) and not (
            AUDIENCE_HUMAN.search(" ".join(clauses)) and token.lemma_ == "recruit"
        ):
            continue
        passive = any(arg.dep_ == "nsubjpass" for arg in arguments)
        polarity, modality = assertion(token, None, "H_SURVEY_FRAME", None)
        owner, agent_text, rule = actor_for(row, token, "H_SURVEY_FRAME", None, passive,
                                           bool(ARTICLE_FRAME.search(row.raw_text)))
        payload = located(row, token)
        yield {
            "fact_id": f"{row.sentence_id}:{payload['start']}:SURVEY", "sentence_id": row.sentence_id,
            "action": "SURVEY", "actor": owner, "agent_text": agent_text, "actor_rule_id": rule,
            "predicate": payload, "lemma": token.lemma_, "polarity": polarity, "modality": modality,
            "audience": "HUMAN", "voice": "PASSIVE" if passive else "ACTIVE",
            "arguments": [], "scope": {"level": "UNRESOLVED", "targets": []},
            "spans": [vars(span) for span in row.sources], "rule_id": "H_SURVEY_FRAME",
        }


def human_event(row, fact, peers):
    action = fact["action"]
    if action not in ACTS | {"SURVEY"} or fact["polarity"] != "AFFIRMED" or fact["modality"] != "ASSERTED":
        return None
    text = clause_text(row, fact, peers)
    subject = " ".join(arg["text"] for arg in fact["arguments"] if arg["role"] in {"subject", "by", "agent"})
    agent = fact.get("agent_text", "")
    explicit_human = bool(AUDIENCE_HUMAN.search(agent + " " + subject) or EVAL_HUMAN.search(text))
    model = (fact["audience"] == "MODEL" or AUDIENCE_MODEL.search(agent + " " + subject)
             or AUTOMATED.search(text) or BY_MODEL.search(text))
    if action == "USE" and any(
        arg["role"] == "object" and (AUDIENCE_MODEL.search(arg["text"]) or arg["kind"] == "MODEL")
        for arg in fact["arguments"]
    ):
        model_purpose = any(arg["role"] == "as" and EVAL_TASK.search(arg["text"]) for arg in fact["arguments"])
        predicate = next((token for token in row.span if token.idx - row.parse_start == fact["predicate"]["start"]), None)
        if predicate is not None:
            model_purpose |= any(child.dep_ in {"xcomp", "advcl"} and (
                EVAL_TASK.fullmatch(child.lemma_) or ANNOTATE_TASK.fullmatch(child.lemma_)
            ) for child in predicate.children)
        if model_purpose:
            return "AUTOMATED", topic(row.raw_text) or "HUMAN_EVALUATION", "H_MODEL_USED_AS_RATER"
    if action == "USE" and REUSED.search(text):
        return "REUSED_DATA", "ANNOTATION", "H_PREVIOUSLY_ANNOTATED_INPUT"
    if action == "ANNOTATE" and fact["voice"] == "PASSIVE" and ORIGINAL_DATA.search(text):
        return "REUSED_DATA", "ANNOTATION", "H_ORIGINAL_DATA_ANNOTATION"
    if model and (action != "USE" or EVAL_TASK.search(text) or ANNOTATE_TASK.search(text)):
        return "AUTOMATED", topic(text) or "HUMAN_EVALUATION", "H_MODEL_OR_AUTOMATED_ACTOR"
    if action == "ANNOTATE":
        kind = "ANNOTATION"
    elif action == "SURVEY":
        kind = "SURVEY"
    elif action == "INSTRUCT" and fact["audience"] == "HUMAN":
        requested = " ".join(arg["text"] for arg in fact["arguments"] if arg["role"] == "instruction")
        kind = ("SURVEY" if SURVEY.search(requested)
                else "ANNOTATION" if ANNOTATE_TASK.search(requested)
                else "HUMAN_EVALUATION" if EVAL_TASK.search(requested)
                else topic(text) or "PARTICIPANT_TASK")
    elif action == "EVALUATE" and (explicit_human or fact["lemma"] in {"rate", "judge", "rank"}
                                   and ROLE_AUTHOR.search(agent + " " + subject)):
        kind = "HUMAN_EVALUATION"
    else:
        return None
    if fact["actor"] == tm.EXTERNAL or tm.OUR_PRIOR.search(text) or any(
        arg["role"] in {"in", "from", "by"} and PRIOR_STUDY.search(arg["text"]) for arg in fact["arguments"]
    ):
        return "OTHER_WORK", kind, "H_EXTERNAL_ACTOR"
    if tm.BACKGROUND_SECTION.search(row.section) and not ARTICLE_FRAME.search(text):
        return "UNRESOLVED", kind, "H_BACKGROUND_SCOPE_UNRESOLVED"
    if fact["actor"] == tm.CURRENT:
        if (fact["voice"] == "PASSIVE" and fact["actor_rule_id"] == "MF_OWNER_STUDY_PARTICIPANT"
                and not (ROLE_AUTHOR.search(agent) or ARTICLE_FRAME.search(text) or re.match(r"our\b", agent, re.I))):
            return "UNRESOLVED", kind, "H_PASSIVE_WITHOUT_CURRENT_STUDY_ANCHOR"
        return "CURRENT", kind, "H_CURRENT_HUMAN_ACTION"
    if fact["actor"] == tm.UNKNOWN and (fact["audience"] == "HUMAN" or explicit_human or action == "ANNOTATE"):
        return "UNRESOLVED", kind, "H_STUDY_ACTOR_UNRESOLVED"
    return None


def experiment_links(fact, by_fact, experiments, row):
    exact = by_fact.get(fact["fact_id"], ())
    if exact:
        return sorted(exact), "H_EXACT_EXECUTION_FACT"
    targets = {entity_id for target in fact["scope"]["targets"] for entity_id in target["entity_ids"]}
    if not targets:
        return [], None
    candidates = [exp["experiment_id"] for exp in experiments if exp["role"] != "OTHER_WORK"
                  and row.paragraph_id in exp["paragraph_ids"]
                  and targets & {item["entity_id"] for item in exp["targets"]}]
    return (candidates, "H_UNIQUE_EXPERIMENT_SCOPE") if len(candidates) == 1 else ([], None)


def register(event, fact, row, studies, linked, experiment_rule):
    status, kind, reason = event
    labels = study_labels(row.raw_text)
    scope_ids = sorted({key for target in fact["scope"]["targets"] for key in target["entity_ids"]})
    task_names = [target["text"] for target in fact["scope"]["targets"]
                  if target["kind"] in {"MODEL", "DATASET", "EXPERIMENT", "TASK", "TARGET"}]
    matching = []
    for study in studies:
        if study["status"] != status:
            continue
        if labels or study["labels"]:
            if labels and set(labels) == set(study["labels"]):
                matching.append(study)
            continue
        if study["kind"] != kind:
            continue
        if row.paragraph_id in study["paragraph_ids"] and not GROUP_WORDS.search(row.raw_text):
            if scope_ids and study["scope_entity_ids"] and not set(scope_ids) & set(study["scope_entity_ids"]):
                continue
            if linked and study["experiment_ids"] and not set(linked) & set(study["experiment_ids"]):
                continue
            matching.append(study)
    study = matching[0] if len(matching) == 1 else None
    if study is None:
        study = {
            "study_id": f"hs:{fact['fact_id']}", "status": status, "kind": kind, "kinds": [], "labels": labels,
            "facts": [], "materials": [], "experiment_ids": [], "paragraph_ids": [],
            "scope_entity_ids": [], "scope_text": [],
        }
        studies.append(study)
    study["facts"].append({
        "fact_id": fact["fact_id"], "sentence_id": row.sentence_id, "actor": fact["actor"],
        "performer": fact.get("agent_text", ""), "audience": fact.get("audience"),
        "spans": fact["spans"], "rule_id": reason, "experiment_link_rule": experiment_rule,
    })
    for field, values in (("experiment_ids", linked), ("paragraph_ids", [row.paragraph_id]),
                          ("scope_entity_ids", scope_ids), ("scope_text", task_names), ("kinds", [kind])):
        study[field] = sorted(set(study[field]) | set(values))
    return study


def candidates_for(material, studies):
    candidates = [study for study in studies if study["status"] == "CURRENT"]
    if material["audience"] == "MODEL":
        return [], "H_MODEL_AUDIENCE"
    if labels := material.get("scope_labels"):
        explicit = [study for study in candidates if set(labels) & set(study["labels"])]
        covered = {label for study in explicit for label in study["labels"]}
        if not set(labels) <= covered:
            return [], "H_STUDY_LABEL_UNRESOLVED"
        # A purported label can be reused by two unrelated tasks.
        if any(sum(label in study["labels"] for study in explicit) != 1 for label in labels):
            return [], "H_MULTIPLE_STUDIES"
        return explicit, "H_EXPLICIT_STUDY_LABEL"
    relevant = [study for study in candidates if material["topic"] in study["kinds"] or not material["topic"]]
    if material.get("shared") and relevant:
        return relevant, "H_EXPLICIT_SHARED_INSTRUCTIONS"
    if material["rule_id"] == "H_DIRECT_INSTRUMENT" and material["audience"] == "UNRESOLVED":
        return [], "H_INSTRUMENT_AUDIENCE_UNRESOLVED"
    near = [study for study in relevant if set(study["paragraph_ids"]) & set(material["paragraph_ids"])]
    if len(near) == 1:
        return near, "H_SAME_PARAGRAPH"
    if not near and len(relevant) == 1 and (material["audience"] == "HUMAN" or material["topic"]):
        return relevant, "H_UNIQUE_COMPATIBLE_STUDY"
    return [], "H_MULTIPLE_STUDIES" if len(near or relevant) > 1 else "H_NO_CONFIRMED_STUDY"


def attach_material(study, material, state, rule):
    current = study["materials"]
    key = material["material_id"]
    existing = next((item for item in current if item["material_id"] == key), None)
    if existing is None:
        current.append({"material_id": key, "state": state, "rule_id": rule, "topic": material.get("topic")})
    elif state == "FULL_INSTRUCTIONS" and existing["state"] != state:
        existing.update(state=state, rule_id=rule)


def completeness(material, declared_full=False):
    if (material["explicit_completeness"] or declared_full) and material["response_format"]:
        return "FULL_INSTRUCTIONS"
    return "INSTRUCTION_EXCERPT"


def attach_instruments(studies, blocks, references, appendices):
    unresolved = []
    matched = set()
    for ref in references:
        candidates, rule = candidates_for(ref, studies)
        expected = set(ref["appendices"])
        local = [block for block in blocks if block["appendix"] in expected and block["audience"] != "MODEL"
                 and (not ref["topic"] or not block["topic"] or ref["topic"] == block["topic"])]
        if expected and expected <= appendices.keys():
            ref["state"] = "REFERRED_AVAILABLE"
            ref["target_spans"] = [span for key in sorted(expected) for span in appendices[key]]
        else:
            ref["state"] = "UNAVAILABLE_IN_INPUT"
        for study in candidates:
            attach_material(study, ref, ref["state"], rule)
            if ref["state"] != "REFERRED_AVAILABLE":
                continue
            applicable = [block for block in local if not block["scope_labels"]
                          or set(block["scope_labels"]) & set(study["labels"])]
            if len(applicable) == 1 or applicable and all(block["scope_labels"] for block in applicable):
                for block in applicable:
                    attach_material(study, block, completeness(block, ref["explicit_completeness"]),
                                    "H_STUDY_APPENDIX_REFERENCE")
                    matched.add(block["material_id"])
            elif applicable:
                unresolved.append({"material_id": ref["material_id"], "study_id": study["study_id"],
                                   "reason": "H_MULTIPLE_APPENDIX_INSTRUMENTS"})
        if not candidates:
            unresolved.append({"material_id": ref["material_id"], "reason": rule})
    for block in blocks:
        if block["material_id"] in matched:
            continue
        candidates, rule = candidates_for(block, studies)
        for study in candidates:
            attach_material(study, block, completeness(block), rule)
        if not candidates:
            unresolved.append({"material_id": block["material_id"], "reason": rule})
    return unresolved


def study_status(study):
    if study["status"] != "CURRENT":
        return "UNCLEAR" if study["status"] == "UNRESOLVED" else "OUT_OF_SCOPE", [study["facts"][0]["rule_id"]]
    evidence = {item["state"] for item in study["materials"]}
    full = [item["topic"] for item in study["materials"] if item["state"] == "FULL_INSTRUCTIONS"]
    if full and (None in full or set(study["kinds"]) <= set(full) or len(study["kinds"]) == 1):
        return "PRESENT", []
    if "UNAVAILABLE_IN_INPUT" in evidence:
        return "UNCLEAR", ["H_DECISIVE_MATERIAL_UNAVAILABLE"]
    if evidence & {"FULL_INSTRUCTIONS", "INSTRUCTION_EXCERPT", "TASK_SUMMARY"}:
        return "PARTIAL", ["H_FULL_INSTRUCTIONS_UNVERIFIED"]
    if "REFERRED_AVAILABLE" in evidence:
        return "UNCLEAR", ["H_REFERRED_INSTRUCTIONS_UNVERIFIED"]
    return "UNCLEAR", ["H_NO_LINKED_INSTRUCTIONS"]


def inspect_human_studies(document):
    rows = {row.sentence_id: row for row in document.sentences if row.kind != "references"}
    peers_by_sentence = defaultdict(list)
    for fact in document.methodology_facts:
        peers_by_sentence[fact["sentence_id"]].append(fact)
    experiments = document.experiment_diagnostics["experiments"]
    by_fact = defaultdict(set)
    for experiment in experiments:
        for step in experiment["execution"]:
            by_fact[step["fact_id"]].add(experiment["experiment_id"])
    studies, negatives, summaries, frames = [], [], [], []
    for row in rows.values():
        peers = peers_by_sentence[row.sentence_id]
        if negation := negative_scope(row, peers):
            negatives.append(negation)
        supplement = list(survey_frames(row))
        frames.extend(supplement)
        for fact in [*peers, *supplement]:
            event = human_event(row, fact, peers if fact in peers else supplement)
            if not event:
                continue
            linked, rule = experiment_links(fact, by_fact, experiments, row)
            study = register(event, fact, row, studies, linked, rule)
            instruction_args = [arg for arg in fact["arguments"] if arg["role"] == "instruction"]
            if event[0] == "CURRENT" and (
                fact["action"] == "INSTRUCT" and instruction_args
                or fact["action"] in {"ANNOTATE", "EVALUATE"} and TASK_DESCRIPTION.search(row.raw_text)
            ):
                summary = {"material_id": f"summary:{fact['fact_id']}", "sentence_ids": [row.sentence_id],
                           "spans": [span for arg in instruction_args for span in arg["spans"]] or fact["spans"],
                           "rule_id": "H_REPORTED_TASK_SUMMARY"}
                summaries.append(summary)
                attach_material(study, summary, "TASK_SUMMARY", "H_SAME_TASK_FACT")
    blocks, appendices, descriptive = collect_materials(document)
    references = [ref for row in rows.values() if not tm.BACKGROUND_SECTION.search(row.section)
                  and not tm.OUR_PRIOR.search(row.raw_text) and (ref := material_reference(row))]
    unresolved = attach_instruments(studies, blocks, references, appendices)
    for study in studies:
        study["H-a"], study["reasons"] = study_status(study)
    current = [study for study in studies if study["status"] == "CURRENT"]
    counts = {status: sum(study["H-a"] == status for study in current) for status in ("PRESENT", "PARTIAL", "UNCLEAR")}
    absent = any(item["covers_all_human_studies"] for item in negatives)
    uncertain_study = any(study["status"] == "UNRESOLVED" for study in studies)
    if absent and not current and not uncertain_study:
        status, reasons = "NOT_APPLICABLE", ["H_EXPLICIT_DOCUMENT_WIDE_ABSENCE"]
    elif absent and current:
        status, reasons = "UNCLEAR", ["H_CONFLICTING_APPLICABILITY_EVIDENCE"]
    elif any("H_DECISIVE_MATERIAL_UNAVAILABLE" in study["reasons"] for study in current):
        status, reasons = "UNCLEAR", ["H_DECISIVE_MATERIAL_UNAVAILABLE"]
    elif counts["PARTIAL"] or counts["PRESENT"] and counts["UNCLEAR"]:
        status, reasons = "PARTIAL", ["H_PARTLY_SUPPORTED_STUDIES"]
    else:
        status = "UNCLEAR"
        reasons = ["H_INVENTORY_COVERAGE_UNVERIFIED" if current else "H_APPLICABILITY_UNRESOLVED"]
    return {
        "studies": studies, "study_frames": frames, "negative_declarations": negatives,
        "instruction_blocks": blocks, "material_references": references, "task_summaries": summaries,
        "unresolved_links": unresolved, "descriptive": descriptive,
        "H-a": {"status": status, "coverage": "UNVERIFIED", "study_counts": counts, "reasons": reasons},
    }
