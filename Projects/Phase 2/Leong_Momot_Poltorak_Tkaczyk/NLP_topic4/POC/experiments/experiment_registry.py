"""Experimental inventory and scope-aware E-a/E-b/E-c diagnostics."""
from collections import Counter, defaultdict
from copy import deepcopy
import re

import attribution as tm
from artifacts import assess_artifact, exact_name
from experiment_evidence import (LOCAL_BASELINE, LOCAL_FOR, confirmed, modes, observations)

EXECUTION = {"TRAIN", "INFERENCE", "EVALUATE"}
ENDPOINT_ROLES = {"object", "patient", "on", "with", "using", "against", "for", "subject"}
AUXILIARY = re.compile(r"\b(?:ablation|sensitivity|sanity check|pilot stud|diagnostic experiment)\w*\b", re.I)
COMPARISON = re.compile(r"\bbaselines?\b|\b(?:against|competitors?)\b", re.I)
MAIN_RESULTS = re.compile(r"\b(?:main|primary)\s+(?:results|experiments?|comparisons?|evaluation)\b", re.I)
RESULTS = re.compile(r"^(?:(?:main|experimental) )?results?$", re.I)
CAPTION = re.compile(r"(?mi)^\s*(Table\s+[\w.]+\s*[:.]\s*[^\n]+)")
HUMAN_EVALUATION = re.compile(r"\b(?:human evaluation|human raters?|annotators?|participants?)\b", re.I)
DOC_BACKGROUND = tm.BACKGROUND_SECTION
BARE_NAME = re.compile(r"[A-Z][\w]*(?:[-./][\w]+)*")
TYPE_WORDS = {
    "DATASET": re.compile(r"\b(?:datasets?|corpus|corpora|benchmarks?|treebanks?)\b", re.I),
    "MODEL": re.compile(r"\b(?:models?|encoders?|decoders?|checkpoints?|pre[- ]?trained weights)\b", re.I),
    "TASK": re.compile(r"\btasks?\b", re.I),
}
LEXICAL_METRIC = re.compile(r"\b(?:metric|measure|score|entropy|accuracy|precision|recall|loss|perplexity|f1|rouge|bleu)\b",
                            re.I)
TYPE_ALIAS = re.compile(r"^(?:the |our |a |an )|\s+(?:dataset|corpus|benchmark|model|encoder|decoder|task|"
                        r"(?:train(?:ing)?|validation|development|test) (?:set|split))$", re.I)
PROFILES = {
    "TRAINING": ["optimizer", "learning_rate", "batch_size", "epochs"],
    "FINE_TUNING": ["optimizer", "learning_rate", "batch_size", "epochs"],
    "INFERENCE": ["decoding", "max_tokens", "temperature"],
    "ZERO_SHOT": ["prompt", "decoding"],
    "FEW_SHOT": ["prompt", "decoding"],
    "CROSS_VALIDATION": [],
}
TRAINING_ONLY_SETTINGS = {"optimizer", "learning_rate", "epochs", "weight_decay"}


def phrase_name(text, kind):
    text = TYPE_ALIAS.sub("", text.strip()).strip()
    if not text or TYPE_WORDS[kind].fullmatch(text) or LEXICAL_METRIC.fullmatch(text):
        return None
    if text.lower() == "baseline":
        return text
    if BARE_NAME.fullmatch(text):
        return text
    # Admit names separated from a typed head by modifiers, using the existing fact span.
    if match := re.search(r"\b([A-Z][\w]*(?:[-./][\w]+)*)\s+(?:model|dataset|corpus|task)\b", text):
        return match[1]
    return None


def target(artifact, kind, text):
    name = artifact["name"] if artifact else phrase_name(text, kind)
    if name and LEXICAL_METRIC.fullmatch(name):
        return None
    if not name and (not artifact or not artifact["entity_id"]):
        return None
    if artifact and artifact.get("version") and artifact["version"] not in (name or "").lower():
        name = f"{name} {artifact['version']}" if name else None
    return {"key": artifact["artifact_id"] if artifact else f"{kind}:{name}", "name": name, "text": text,
            "artifact_id": artifact["artifact_id"] if artifact else None,
            "entity_id": artifact["entity_id"] if artifact else None, "kind": kind}


def nested_dataset_targets(row, fact, known_artifacts):
    """Keep dataset PPs the parser attached inside a model argument."""
    for token in row.span:
        if token.dep_ != "pobj" or token.head.lower_ != "on":
            continue
        location = token.idx - row.parse_start
        if not any(arg["role"] in {"object", "patient", "on", "with"} and arg["start"] <= location < arg["end"]
                   for arg in fact["arguments"]):
            continue
        text = tm.phrase(token)
        if not (TYPE_WORDS["DATASET"].search(text) or re.search(r"\b(?:test|training|validation) (?:set|split)\b",
                                                              text, re.I)):
            continue
        candidates = [item for item in known_artifacts if item["type"] == "DATASET" and item["name"]
                      and exact_name(item["name"]).search(text)]
        if item := target(candidates[0] if len(candidates) == 1 else None, "DATASET", text):
            item["binding"] = "EX_DATASET_PREPOSITION"
            yield item


def targets_for(row, fact, by_fact, known_artifacts):
    targets = {}
    action = fact["action"]
    for artifact, connection in by_fact.get(fact["fact_id"], ()):
        if artifact["type"] not in {"MODEL", "DATASET"} or connection["role"] not in ENDPOINT_ROLES:
            continue
        if connection["role"] == "on" and artifact["type"] == "MODEL":
            continue
        phrase = next((mention["text"] for mention in artifact["mentions"] if mention["sentence_id"] == row.sentence_id),
                      artifact["name"] or artifact["mentions"][0]["text"])
        if item := target(artifact, artifact["type"], phrase):
            targets[item["key"]] = item
    for argument in fact["arguments"]:
        if argument["role"] not in ENDPOINT_ROLES:
            continue
        kind = argument["kind"]
        if kind not in TYPE_WORDS:
            if argument["role"] == "on" and action in EXECUTION:
                kind = "DATASET"
            elif argument["role"] == "object" and action in {"TRAIN", "EVALUATE"}:
                kind = "MODEL"
            else:
                continue
        item = target(None, kind, argument["text"])
        if item is not None and not any(
            old["kind"] == kind and (
                item["name"] == old["name"] or old["entity_id"] in argument["entity_ids"]
            ) for old in targets.values()
        ):
            item["entity_id"] = argument["entity_ids"][0] if len(argument["entity_ids"]) == 1 else None
            targets[item["key"]] = item
    for item in nested_dataset_targets(row, fact, known_artifacts):
        if not any(known["kind"] == "DATASET" and known["name"] == item["name"] for known in targets.values()):
            targets[item["key"]] = item
    return list(targets.values())


def by_kind(targets, kind):
    return [item for item in targets if item["kind"] == kind]


def identities(targets, kind):
    return {item["name"] or item["key"] for item in by_kind(targets, kind)}


def role(row, fact):
    if fact["actor"] == tm.EXTERNAL or DOC_BACKGROUND.search(row.section):
        return "OTHER_WORK"
    if not confirmed(fact):
        return "UNRESOLVED"
    context = f"{row.section} {row.raw_text}"
    if AUXILIARY.search(context):
        return "AUXILIARY"
    if COMPARISON.search(context):
        return "COMPARISON"
    if MAIN_RESULTS.search(context) or fact["action"] == "EVALUATE" and RESULTS.fullmatch(row.section):
        return "MAIN"
    return "UNRESOLVED"


def new_experiment(row, fact, targets):
    return {"experiment_id": f"ex:{fact['fact_id']}", "targets": targets,
            "execution": [], "modes": [], "role": role(row, fact), "role_evidence": [],
            "sections": [], "paragraph_ids": [], "setup_evidence": [], "settings": []}


def append_execution(record, row, fact, targets, association):
    record["execution"].append({
        "action": fact["action"], "fact_id": fact["fact_id"], "sentence_id": row.sentence_id,
        "actor": fact["actor"], "polarity": fact["polarity"], "modality": fact["modality"],
        "association": association, "target_keys": [item["key"] for item in targets],
        "target_bindings": {item["key"]: item["binding"] for item in targets if "binding" in item},
        "evidence_ids": fact.get("evidence_ids", [row.sentence_id]), "spans": fact["spans"],
    })
    for name in modes(row.raw_text, fact["action"]):
        if name not in record["modes"]:
            record["modes"].append(name)
    if row.section not in record["sections"]:
        record["sections"].append(row.section)
    if row.paragraph_id not in record["paragraph_ids"]:
        record["paragraph_ids"].append(row.paragraph_id)
    current_keys = {item["key"] for item in record["targets"]}
    record["targets"].extend(item for item in targets if item["key"] not in current_keys)
    label = role(row, fact)
    record["role_evidence"].append({"role": label, "sentence_id": row.sentence_id,
                                    "fact_id": fact["fact_id"], "spans": fact["spans"]})
    if record["role"] == "UNRESOLVED" and label != "UNRESOLVED":
        record["role"] = label


def match_execution(experiment, row, fact, targets):
    if not confirmed(fact) or not any(execution["actor"] == tm.CURRENT for execution in experiment["execution"]):
        return False
    label = role(row, fact)
    if "OTHER_WORK" in {label, experiment["role"]} or {label, experiment["role"]} == {"COMPARISON", "MAIN"}:
        return False
    if "AUXILIARY" in {label, experiment["role"]} and label != experiment["role"]:
        return False
    incoming_modes = set(modes(row.raw_text, fact["action"]))
    shot_modes = {"ZERO_SHOT", "FEW_SHOT"}
    named_shot = incoming_modes & shot_modes
    known_shot = set(experiment["modes"]) & shot_modes
    if named_shot and known_shot and named_shot != known_shot:
        return False
    if ({"ZERO_SHOT", "FEW_SHOT"} & incoming_modes and {"TRAINING", "FINE_TUNING"} & set(experiment["modes"])
            or {"ZERO_SHOT", "FEW_SHOT"} & set(experiment["modes"])
            and {"TRAINING", "FINE_TUNING"} & incoming_modes):
        return False
    model = identities(targets, "MODEL")
    dataset = identities(targets, "DATASET")
    known_model = identities(experiment["targets"], "MODEL")
    known_dataset = identities(experiment["targets"], "DATASET")
    task = identities(targets, "TASK")
    known_task = identities(experiment["targets"], "TASK")
    if (task and known_task and task != known_task
            or dataset and known_dataset and not dataset & known_dataset):
        return False
    if model and known_model:
        if model == known_model:
            return True
        return fact["action"] == "EVALUATE" and model < known_model and bool(dataset & known_dataset)
    return bool(dataset & known_dataset) and (not model or not known_model)


def build_registry(rows, facts, by_fact, artifacts_by_sentence):
    experiments = []
    unassigned = []
    links = {}
    for fact in sorted(facts, key=lambda item: item["action"] == "EVALUATE"):
        if fact["action"] not in EXECUTION or fact["polarity"] != "AFFIRMED" or fact["modality"] != "ASSERTED":
            continue
        row = rows[fact["sentence_id"]]
        if fact["action"] == "EVALUATE" and HUMAN_EVALUATION.search(row.raw_text):
            continue
        targets = targets_for(row, fact, by_fact, artifacts_by_sentence[row.sentence_id])
        if not targets and not (confirmed(fact) and modes(row.raw_text, fact["action"])
                                and MAIN_RESULTS.search(row.raw_text)):
            continue
        matches = [item for item in experiments if match_execution(item, row, fact, targets)]
        if len(matches) > 1:
            unassigned.append({"fact_id": fact["fact_id"], "sentence_id": row.sentence_id, "spans": fact["spans"],
                               "reason": "EX_MULTIPLE_EXECUTION_CANDIDATES",
                               "candidate_experiment_ids": [item["experiment_id"] for item in matches]})
            continue
        if matches:
            experiment = matches[0]
            association = "EX_MATCHED_EXECUTION"
        else:
            experiment = new_experiment(row, fact, targets)
            association = "EX_EXECUTION_ANCHOR"
            experiments.append(experiment)
        append_execution(experiment, row, fact, targets, association)
        links[fact["fact_id"]] = (experiment, targets)
    return experiments, links, unassigned


def captions(document, experiments):
    for page in document.pages:
        for caption in CAPTION.finditer(page["text"]):
            text = caption[1]
            is_main = MAIN_RESULTS.search(text)
            is_auxiliary = AUXILIARY.search(text)
            if not (is_main or is_auxiliary):
                continue
            candidates = [experiment for experiment in experiments if experiment["role"] == "UNRESOLVED"
                          and any(step["actor"] == tm.CURRENT for step in experiment["execution"])
                          and any(item["name"] and exact_name(item["name"]).search(text)
                                  for item in experiment["targets"])]
            if len(candidates) != 1:
                continue
            experiment = candidates[0]
            experiment["role"] = "AUXILIARY" if is_auxiliary else "MAIN"
            experiment["role_evidence"].append({
                "role": experiment["role"], "rule_id": "EX_EXPLICIT_CAPTION", "text": text,
                "spans": [{"page": page["pdf_page"], "start": caption.start(1), "end": caption.end(1)}],
            })


def members(experiment):
    # An execution with multiple models is a group, not a model-by-dataset product.
    return {item["key"] for item in by_kind(experiment["targets"], "MODEL")} or {"group"}


def local_targets(observation, experiment):
    if refers_to_baseline(observation) and experiment["role"] == "COMPARISON":
        models = by_kind(experiment["targets"], "MODEL")
        if len(models) == 1:
            return models
        baselines = [item for item in models if COMPARISON.search(item["text"])]
        return baselines if len(baselines) == 1 else []
    scope_targets = observation["scope"].get("targets", ())
    ids = {identity for item in scope_targets for identity in item.get("entity_ids", ())}
    scope_text = " ".join(item["text"] for item in scope_targets)
    # A name only in a local 'for ...' qualifier can survive an imperfect spaCy split.
    text = scope_text + (" " + observation["text"] if LOCAL_FOR.search(observation["text"]) else "")
    return [item for item in experiment["targets"] if item["entity_id"] in ids
            or item["name"] and exact_name(item["name"]).search(text)]


def refers_to_baseline(observation):
    return LOCAL_BASELINE.search(observation["text"]) or any(
        re.fullmatch(r"(?:the |our )?baseline", item["text"], re.I)
        for item in observation["scope"].get("targets", ())
    )


def associate(observation, experiments, execution_links):
    eligible = [exp for exp in experiments if exp["role"] != "OTHER_WORK"
                and any(step["actor"] == tm.CURRENT for step in exp["execution"])]
    if not eligible:
        return [], "EX_NO_CURRENT_EXPERIMENT"
    # Observations directly expressed by an execution predicate already have identity.
    if observation["fact_id"] in execution_links:
        exp, targets = execution_links[observation["fact_id"]]
        keys = {item["key"] for item in by_kind(targets, "MODEL")}
        return [(exp, keys or members(exp))], "EX_SAME_PREDICATE"
    if observation["actor"] == tm.UNKNOWN:
        eligible = [exp for exp in eligible if observation["paragraph_id"] in exp["paragraph_ids"]]
    local = [(exp, local_targets(observation, exp)) for exp in eligible]
    scoped = [(exp, matching) for exp, matching in local if matching]
    if len(scoped) == 1:
        exp, matching = scoped[0]
        keys = {item["key"] for item in by_kind(matching, "MODEL")}
        return [(exp, keys or members(exp))], "EX_LOCAL_TARGET"
    if len(scoped) > 1:
        shared_dataset = observation["kind"] == "split" and all(
            matching and all(item["kind"] == "DATASET" for item in matching) for _, matching in scoped
        ) and len(set.intersection(*[identities(matching, "DATASET") for _, matching in scoped])) == 1
        if shared_dataset:
            return [(exp, members(exp)) for exp, _ in scoped], "EX_SHARED_DATASET"
        if observation["explicit_group"]:
            return [(exp, {item["key"] for item in by_kind(matching, "MODEL")} or members(exp))
                    for exp, matching in scoped], "EX_GROUP_SCOPE"
        return [], "EX_MULTIPLE_SETUP_CANDIDATES"
    if LOCAL_FOR.search(observation["text"]) or refers_to_baseline(observation) or has_local_scope(observation):
        return [], "EX_LOCAL_TARGET_UNRESOLVED"
    if observation["explicit_group"] or observation["scope"]["level"] == "DOCUMENT":
        return [(exp, members(exp)) for exp in eligible], "EX_GROUP_SCOPE"
    if observation["scope"].get("method") == "MF_SCOPE_AMBIGUOUS":
        return [], "EX_AMBIGUOUS_REFERENCE"
    nearby = [exp for exp in eligible if observation["paragraph_id"] in exp["paragraph_ids"]]
    if len(nearby) == 1:
        return [(nearby[0], members(nearby[0]))], "EX_UNIQUE_PARAGRAPH"
    return [], "EX_MULTIPLE_SETUP_CANDIDATES" if nearby else "EX_SCOPE_UNRESOLVED"


def has_local_scope(observation):
    implementation = observation.get("implementation")
    return any(item["kind"] in {"MODEL", "DATASET", "EXPERIMENT", "TASK", "TARGET"}
               and not re.match(r"^(?:all|every|each|both|any)\b", item["text"], re.I)
               and not (implementation and item["text"] in implementation)
               for item in observation["scope"].get("targets", ()))


def setting_conflicts(entries, member):
    effective = []
    conflicts = []
    by_parameter = defaultdict(list)
    for entry in entries:
        if entry["kind"] == "setting" and member in entry["applies_to"] and entry["state"] in {
            "SELECTED", "DEFAULT_IDENTIFIABLE"
        }:
            by_parameter[entry["parameter"]].append(entry)
    for key, records in by_parameter.items():
        overrides = [entry for entry in records if entry["override"] and entry["association"] == "EX_LOCAL_TARGET"]
        if overrides:
            records = [entry for entry in records if entry["association"] != "EX_GROUP_SCOPE"]
        choices = {(tuple(entry["values"]), entry["implementation"]) for entry in records}
        if len(choices) > 1:
            conflicts.append(key)
        elif choices:
            effective.append({"parameter": key, "values": records[0]["values"],
                              "implementation": records[0]["implementation"],
                              "observation_ids": [entry["id"] for entry in records]})
    return effective, conflicts


def evaluate_setup(experiment):
    entries = experiment["setup_evidence"]
    datasets = {item["key"] for item in by_kind(experiment["targets"], "DATASET")}
    if any(entry["kind"] == "split" and "CROSS_VALIDATION" in modes(entry["text"], "SPLIT") for entry in entries):
        if "CROSS_VALIDATION" not in experiment["modes"]:
            experiment["modes"].append("CROSS_VALIDATION")
    members_found = []
    experiment_modes = set(experiment["modes"])
    inference_only = "INFERENCE" in experiment_modes and not experiment_modes & {"TRAINING", "FINE_TUNING"}
    for member in sorted(members(experiment)):
        local = [entry for entry in entries if member in entry["applies_to"]]
        split_entries = [entry for entry in local if entry["kind"] == "split" and entry["state"] == "SUPPORTED"]
        supported_split = {key for entry in split_entries for key in entry["dataset_keys"]}
        split = bool(split_entries) and datasets <= supported_split
        procedure = any(entry["kind"] == "procedure" for entry in local)
        search = {entry["state"] for entry in local if entry["kind"] == "search"}
        applicable_settings = [entry for entry in local if not (
            inference_only and entry.get("parameter") in TRAINING_ONLY_SETTINGS
        )]
        settings, conflicts = setting_conflicts(applicable_settings, member)
        missing = []
        if not split:
            missing.append("EX_SPLIT_UNRESOLVED")
        if not procedure:
            missing.append("EX_PROCEDURE_UNRESOLVED")
        if {"PROCEDURE", "NO_SEARCH"} <= search:
            missing.append("EX_CONFLICTING_SEARCH_DECLARATIONS")
            search_status = "UNCLEAR"
        elif search & {"PROCEDURE", "NO_SEARCH"}:
            search_status = "PRESENT"
        elif search:
            search_status = "PARTIAL"
            missing.append("EX_SEARCH_PROCEDURE_UNRESOLVED")
        else:
            search_status = "UNCLEAR"
            missing.append("EX_SEARCH_REPORTING_UNRESOLVED")
        if not settings:
            missing.append("EX_FINAL_SETTINGS_UNRESOLVED")
        if conflicts:
            missing.append("EX_CONFLICTING_FINAL_SETTINGS")
        if any(entry["state"] == "DEFAULT_UNIDENTIFIED" for entry in applicable_settings):
            missing.append("EX_DEFAULT_IMPLEMENTATION_UNRESOLVED")
        if settings:
            missing.append("EX_RELEVANT_SETTING_COVERAGE_UNVERIFIED")
        members_found.append({
            "member_key": member, "split": split, "procedure": procedure, "search_evidence": sorted(search),
            "datasets_without_split": sorted(datasets - supported_split),
            "settings": settings, "conflicting_parameters": conflicts, "missing_or_unresolved": missing,
            "E-a": "PRESENT" if split and procedure else "PARTIAL" if split_entries or procedure else "UNCLEAR",
            "E-b": search_status, "E-c": "PARTIAL" if settings else "UNCLEAR",
        })
    experiment["settings"] = members_found
    experiment["profiles"] = {name: PROFILES[name] for name in experiment["modes"] if name in PROFILES}
    experiment["details"] = {}
    for detail in ("E-a", "E-b", "E-c"):
        states = {member[detail] for member in members_found}
        experiment["details"][detail] = {
            "status": "PRESENT" if states == {"PRESENT"} else "PARTIAL" if states - {"UNCLEAR"} else "UNCLEAR",
            "coverage": "UNVERIFIED",
        }


def revised_artifacts(report, experiments):
    refined = deepcopy(report)
    artifacts = {item["artifact_id"]: item for item in refined["artifacts"]}
    updated = []
    linked = defaultdict(list)
    for experiment in experiments:
        if experiment["role"] not in {"MAIN", "COMPARISON"}:
            continue
        execution = {step["fact_id"]: step for step in experiment["execution"] if step["actor"] == tm.CURRENT}
        for item in experiment["targets"]:
            artifact = artifacts.get(item["artifact_id"])
            if not artifact:
                continue
            # A bare parser role is a proposal for a type. Require an independent nominal cue.
            typed = artifact["type"] in TYPE_WORDS and artifact["entity_id"] and any(
                TYPE_WORDS[artifact["type"]].search(mention["text"]) for mention in artifact["mentions"]
            )
            if not typed or not item["name"] or LEXICAL_METRIC.fullmatch(item["name"]):
                continue
            for step in execution.values():
                if item["key"] not in step["target_keys"]:
                    continue
                direct = any(connection["fact_id"] == step["fact_id"] and connection["role"] in ENDPOINT_ROLES
                             and connection["actor"] == tm.CURRENT and connection["polarity"] == "AFFIRMED"
                             and connection["modality"] == "ASSERTED" for connection in artifact["facts"])
                binding = step["target_bindings"].get(item["key"])
                if direct or binding:
                    linked[artifact["artifact_id"]].append({
                        "experiment_id": experiment["experiment_id"], "fact_id": step["fact_id"],
                        "sentence_id": step["sentence_id"], "spans": step["spans"],
                        "rule_id": binding or "EX_TYPED_MAIN_TARGET",
                    })
    for artifact in artifacts.values():
        nominal_type = artifact["type"] in TYPE_WORDS and artifact["entity_id"] and any(
            TYPE_WORDS[artifact["type"]].search(mention["text"]) for mention in artifact["mentions"]
        )
        artifact["type_support"] = "NOMINAL" if nominal_type else "PROVISIONAL"
        additions = linked[artifact["artifact_id"]]
        if additions:
            before = {key: artifact[key] for key in ("qualification", "centrality", "reasons")}
            artifact["experiment_links"] = additions
            for link in additions:
                artifact["signals"].extend({"code": signal, **link} for signal in ("USE", "CENTRAL"))
            assess_artifact(artifact)
            updated.append({"artifact_id": artifact["artifact_id"], "before": before,
                            "after": {key: artifact[key] for key in before}, "links": additions})
        if not nominal_type and artifact["qualification"] == "QUALIFIED":
            before = {key: artifact[key] for key in ("qualification", "centrality", "reasons")}
            artifact["qualification"] = "UNRESOLVED"
            artifact["reasons"] = [*artifact["reasons"], "DA_ARTIFACT_TYPE_PROVISIONAL"]
            updated.append({"artifact_id": artifact["artifact_id"], "before": before,
                            "after": {key: artifact[key] for key in before}, "links": []})
    for detail in refined["details"].values():
        qualified = [key for key in detail["artifact_ids"] if artifacts[key]["qualification"] == "QUALIFIED"]
        detail["qualified_ids"] = qualified
        detail["qualified_with_source_ids"] = [key for key in qualified if artifacts[key]["source_status"] == "ASSIGNED"]
    return refined, updated


def inspect_experiments(document):
    rows = {row.sentence_id: row for row in document.sentences if row.kind != "references"}
    facts = document.methodology_facts
    facts_by_id = {fact["fact_id"]: fact for fact in facts}
    peers = defaultdict(list)
    for fact in facts:
        peers[fact["sentence_id"]].append(fact)
    artifact_report = document.artifact_diagnostics
    by_fact = defaultdict(list)
    artifacts_by_sentence = defaultdict(list)
    for artifact in artifact_report["artifacts"]:
        for connection in artifact["facts"]:
            by_fact[connection["fact_id"]].append((artifact, connection))
        for sentence_id in {mention["sentence_id"] for mention in artifact["mentions"]}:
            artifacts_by_sentence[sentence_id].append(artifact)
    experiments, links, unassigned = build_registry(rows, facts, by_fact, artifacts_by_sentence)
    captions(document, experiments)
    unassigned_setup = []
    for sentence_id, sentence_facts in peers.items():
        row = rows[sentence_id]
        if DOC_BACKGROUND.search(row.section):
            continue
        for observation in observations(row, sentence_facts, facts_by_id):
            assigned, rule = associate(observation, experiments, links)
            if not assigned:
                unassigned_setup.append({**observation, "reason": rule})
            for experiment, targets in assigned:
                dataset_keys = set()
                if observation["kind"] == "split":
                    experiment_datasets = by_kind(experiment["targets"], "DATASET")
                    matching = (links[observation["fact_id"]][1] if rule == "EX_SAME_PREDICATE"
                                else local_targets(observation, experiment))
                    dataset_keys = {item["key"] for item in by_kind(matching, "DATASET")}
                    if rule == "EX_GROUP_SCOPE" or not dataset_keys and len(experiment_datasets) == 1:
                        dataset_keys = {item["key"] for item in experiment_datasets}
                experiment["setup_evidence"].append({**observation, "association": rule,
                                                     "applies_to": sorted(targets), "dataset_keys": sorted(dataset_keys)})
    for experiment in experiments:
        evaluate_setup(experiment)
    relevant = [item for item in experiments if item["role"] in {"MAIN", "COMPARISON"}]
    details = {}
    for detail in ("E-a", "E-b", "E-c"):
        details[detail] = {"status": "UNCLEAR", "coverage": "UNVERIFIED",
                           "main_and_comparison": dict(Counter(item["details"][detail]["status"] for item in relevant))}
    refined, updates = revised_artifacts(artifact_report, experiments)
    return {"experiments": experiments, "unassigned_execution": unassigned, "unassigned_setup": unassigned_setup,
            "details": details, "artifact_updates": updates, "artifact_diagnostics": refined}
