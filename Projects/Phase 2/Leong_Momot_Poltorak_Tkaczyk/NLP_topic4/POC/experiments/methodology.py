"""Predicate-level methodological evidence over the shared S1 parse."""
from collections import defaultdict
import re

import attribution as tm
from entities import TYPES

ACTIONS = {
    "USE": {"use", "adopt", "reuse", "employ", "apply"},
    "CREATE": {"create", "build", "construct", "develop", "introduce", "collect", "assemble"},
    "TRAIN": {"train", "pretrain", "finetune", "fit"},
    "EVALUATE": {"evaluate", "assess", "benchmark", "test", "try", "rate", "score", "validate"},
    "SPLIT": {"split", "partition", "divide"},
    "INFERENCE": {"infer", "decode", "predict"},
    "TUNE": {"tune", "retune", "sweep", "optimize"},
    "SET": {"set", "select", "choose", "fix", "configure"},
    "ANNOTATE": {"annotate", "label", "tag"},
    "INSTRUCT": {"instruct", "ask", "prompt", "request", "tell"},
}
VERBS = {lemma: action for action, lemmas in ACTIONS.items() for lemma in lemmas}
ACTIVITIES = {"evaluation": "EVALUATE", "assessment": "EVALUATE", "annotation": "ANNOTATE",
              "inference": "INFERENCE", "decoding": "INFERENCE", "training": "TRAIN",
              "tuning": "TUNE", "search": "TUNE"}
SUPPORT = {"perform", "conduct", "run", "carry", "do", "carryout"}
OBJECT = {"dobj", "obj", "nsubjpass", "attr", "oprd"}
SCOPE_TYPES = {"MODEL", "DATASET", "EXPERIMENT", "TASK", "STUDY", "TARGET"}
PLAN = {"plan", "intend", "aim"}
HYPOTHETICAL = {"could", "would", "should"}
UNCERTAIN = {"may", "might", "seem", "appear", "suggest"}
ACTORS = {"author", "researcher", "annotator", "participant", "rater", "evaluator", "reviewer", "worker",
          "crowdworker", "expert", "human", "person", "people", "student"}
PARAMETER = re.compile(
    r"\b(?:learning rates?|temperatures?|batch sizes?|epochs?|hyperparameters?|"
    r"weight decay|beam (?:size|width)|top[- ]?[pk]|(?:max(?:imum)? (?:new )?)tokens|"
    r"seeds?|dropout|optimizers?|decoding (?:strategy|settings)|thresholds?)\b", re.I
)
VALUE = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
STUDY_FRAME = re.compile(
    r"\b(?:in|throughout|across|for) (?:this|the (?:present|current)|our) (?:paper|study|work)\b", re.I
)
REFERENCE = re.compile(r"^(?:this|that|these|those|the same)\b", re.I)
LIMITING_PREP = {"for", "on", "in", "against", "across"}
BACKGROUND = re.compile(r"^(?:references|bibliography|acknowledg(?:e)?ments)$", re.I)


def located(row, token, last=None):
    start = token.idx - row.parse_start
    last = last if last is not None else token
    end = last.idx + len(last) - row.parse_start
    return {"start": start, "end": end, "text": row.raw_text[start:end],
            "spans": [vars(span) for span in row.pdf_spans(start, end)]}


def nominal(row, token, mentions, role, kind=None, *, head_only=False):
    parts = [part for part in token.subtree if part in row.span]
    # The local noun phrase excludes subordinate clauses and separately coordinated arguments.
    excluded = {item.i for child in token.children if child.dep_ in tm.CLAUSAL | {"conj", "cc"}
                for item in child.subtree}
    parts = [part for part in parts if part.i not in excluded and not part.is_space and not part.is_punct]
    bounds = located(row, parts[0], parts[-1]) if parts and not head_only else located(row, token)
    start, end = bounds["start"], bounds["end"]
    anchor = token.idx - row.parse_start
    matches = [(entity_kind, entity_id) for left, right, entity_kind, entity_id in mentions
               if start <= left and right <= end and left <= anchor < right]
    kind = kind or TYPES.get(token.lemma_.lower())
    if not kind and matches:
        types = {match[0] for match in matches}
        kind = types.pop() if len(types) == 1 else None
    ids = sorted({entity_id for entity_kind, entity_id in matches if not kind or kind == entity_kind})
    return {"role": role, "kind": kind, "entity_ids": ids, **bounds}


def role_of(token):
    if token.head.dep_ in {"prep", "agent"}:
        return token.head.lower_
    if token.dep_ in tm.SUBJECT:
        return "patient" if token.dep_.endswith("pass") else "subject"
    return "object"


def verbal_frame(token):
    """Recognize common forms the small model misparses, using their local heads."""
    if token.lemma_ == "tune" and token.i >= 2 and token.doc[token.i - 2:token.i].text.lower() == "fine-":
        host = token.head
        model = host if token.dep_ == "compound" else None
        return "TRAIN", "MF_FINE_TUNE", model
    if token.lemma_ in VERBS and token.pos_ in {"VERB", "AUX"} and token.dep_ not in {"amod", "compound"}:
        return VERBS[token.lemma_], "MF_VERB", None
    if token.lemma_ == "train" and token.tag_ in {"VBD", "VBN"} and token.dep_ == "amod" and token.head.dep_ == "appos":
        return "TRAIN", "MF_CITED_TRAIN", token.head
    if (token.lemma_ in VERBS and token.dep_ == "compound" and token.head.dep_ == "conj"
            and token.head.head.pos_ == "VERB" and token.nbor(-1).lower_ in {"and", "or", "nor"}):
        return VERBS[token.lemma_], "MF_COORDINATED_VERB", token.head
    return None, None, None


def local_arguments(token, repaired):
    pairs = []
    for arg in tm.arguments(token):
        # A period inside a token can leave two printed sentences in one spaCy span.
        if (arg.head.dep_ == "prep" and arg.head.i > token.i + 1
                and arg.head.nbor(-1).text.endswith(".") and arg.head.nbor(-1).i > token.i):
            continue
        pairs.append((arg, role_of(arg)))
    if repaired is not None:
        pairs.append((repaired, "object"))
        pairs.extend((arg, role_of(arg)) for arg in tm.arguments(repaired) if arg.head.dep_ == "prep")
    if token.dep_ == "acomp" and token.head.lemma_ == "be" and token.tag_ == "VBN":
        pairs.extend((arg, "patient") for arg in tm.arguments(token.head) if arg.dep_ in tm.SUBJECT)
    if token.dep_ == "advcl" and token.head.i < token.i:
        pairs.extend((arg, role_of(arg)) for arg in tm.arguments(token.head)
                     if arg.head.dep_ == "prep" and token.head.i < arg.head.i < token.i
                     and arg.head.nbor(-1).text.endswith("."))
    if token.dep_ == "conj" and not any(role in {"object", "patient"} for _, role in pairs):
        following = token.nbor() if token.i + 1 < len(token.doc) else None
        if following is not None and following.dep_ == "advmod" and following.head == token.head:
            if following.pos_ in {"PROPN", "NOUN"} and not following.is_lower:
                pairs.append((following, "object"))
    result = []
    for arg, role in pairs:
        result.extend((item, role) for item in (arg, *arg.conjuncts) if item.pos_ not in {"VERB", "AUX"})
    return list(dict.fromkeys(result))


def actor_for(row, token, rule, repaired, passive, frame):
    anchor = tm.discourse_agent(token)
    if rule == "MF_CITED_TRAIN":
        anchor = repaired.head
        prefix = row.raw_text[:token.idx - row.parse_start]
        if not tm.AUTHOR_CUE.search(prefix):
            return tm.UNKNOWN, "", "MF_OWNER_UNRESOLVED"
        return tm.EXTERNAL, prefix.strip(), "MF_OWNER_CITED_ACTOR"
    if repaired is not None:
        if rule == "MF_COORDINATED_VERB":
            anchor = tm.discourse_agent(repaired.head)
        elif anchor is None:
            anchor = tm.discourse_agent(repaired.head.head) if repaired.head.dep_ == "prep" else repaired.head
    if passive and anchor is not None and anchor.dep_ != "pobj":
        anchor = None
    if anchor is not None:
        # Keep the actor nominal local even if a parser attaches the predicate to it.
        surface = tm.phrase(anchor) if not anchor.is_ancestor(token) else anchor.text
        cited = tm.local_citation(anchor, row.span, row.raw_text)
        owner = tm.entity_owner(anchor, surface, cited=cited)
        if owner.label == tm.CURRENT:
            return tm.CURRENT, surface, owner.rule
        if owner.label in {tm.PREVIOUS, tm.EXTERNAL} or tm.AUTHOR_CUE.search(surface):
            return tm.EXTERNAL, surface, "MF_OWNER_EXTERNAL_ACTOR"
        if anchor.lemma_.lower() in ACTORS and not tm.BACKGROUND_SECTION.search(row.section):
            return tm.CURRENT, surface, "MF_OWNER_STUDY_PARTICIPANT"
    if frame and (anchor is None or anchor.lemma_.lower() in {"model", "system", "study"}):
        return tm.CURRENT, "", "MF_OWNER_EXPLICIT_STUDY"
    return tm.UNKNOWN, anchor.text if anchor is not None else "", "MF_OWNER_UNRESOLVED"


def assertion(token, repaired, rule, activity):
    coordination = repaired if rule == "MF_COORDINATED_VERB" else token
    frames = [token]
    negative_frames = [token]
    if coordination.dep_ == "conj" and not any(
        child.dep_ in tm.SUBJECT | {"aux", "auxpass"} for child in token.children
    ):
        head = coordination.head
        join = {child.lower_ for child in head.children if child.dep_ == "cc" and head.i < child.i < token.i}
        if join & {"and", "or", "nor"} and not join & {"but", "yet"}:
            frames.append(head)
        if join & {"or", "nor"} and not join & {"but", "yet"}:
            negative_frames.append(head)
    for node in tuple(frames):
        if node.dep_ in {"xcomp", "ccomp"}:
            frames.append(node.head)
    if rule == "MF_FINE_TUNE" and repaired is not None and repaired.head.dep_ == "prep":
        frames.append(repaired.head.head)
    if token.dep_ == "acomp" and token.head.lemma_ == "be":
        frames.append(token.head)
        negative_frames.append(token.head)
    conditional = any(child.lower_ in {"if", "unless"} for node in frames for child in node.children
                      if child.dep_ == "mark")
    conditional |= any(child.dep_ == "advcl" and any(marker.lower_ in {"if", "unless"} for marker in child.children)
                       for node in frames for child in node.children)
    modals = {child.lower_ for node in frames for child in node.children if child.tag_ == "MD"}
    governors = {node.lemma_ for node in frames if node != token}
    if conditional or modals & HYPOTHETICAL:
        mode = "HYPOTHETICAL"
    elif governors & {"ask", "instruct", "request", "tell", "prompt", "require", "encourage"} or any(
        child.dep_ == "neg" for node in frames if node not in negative_frames for child in node.children
    ):
        mode = "UNCERTAIN"
    elif modals & UNCERTAIN or governors & UNCERTAIN:
        mode = "UNCERTAIN"
    elif "will" in modals or governors & PLAN:
        mode = "PLANNED"
    else:
        mode = "ASSERTED"
    polarity = "NEGATED" if (
        any(child.dep_ == "neg" and not (child.i + 1 < len(child.doc) and child.nbor().lower_ == "only")
            for node in negative_frames for child in node.children)
        or activity is not None and any(child.lower_ == "no" for child in activity.children)
        or token.head.lower_ == "without"
    ) else "AFFIRMED"
    return polarity, mode


def parameter_arguments(row, token, args, previous, mentions, actor):
    parameter = next((arg for arg in args if PARAMETER.search(arg["text"])), None)
    if parameter is None:
        # spaCy sometimes treats 'test learning rates' as verb plus infinitive.
        for child in token.children:
            for head in tm.arguments(child) if child.dep_ == "xcomp" and child.lower_ == "learning" else ():
                if head.lemma_ == "rate":
                    phrase_start = child.idx - row.parse_start
                    candidate = nominal(row, head, mentions, "parameter")
                    phrase_end = candidate["end"]
                    if PARAMETER.search(row.raw_text[phrase_start:phrase_end]):
                        bounds = located(row, child, child.doc[head.right_edge.i])
                        parameter = {"role": "parameter", "kind": None, "entity_ids": [], **bounds}
    if parameter is not None:
        return parameter, ()
    values = {arg["text"] for arg in args if VALUE.fullmatch(arg["text"])}
    matches = [fact for fact in previous if fact["setting_status"] == "TRIED"
               and values and values <= set(fact["setting_values"])
               and fact["polarity"] == "AFFIRMED" and fact["modality"] == "ASSERTED"
               and actor == fact["actor"] == tm.CURRENT]
    if len(matches) == 1 and token.lemma_ in {"select", "choose"}:
        return None, (matches[0],)
    return None, ()


def scope_for(args, frame, previous, earlier, setting_source):
    explicit = []
    references = []
    for arg in args:
        if arg["kind"] not in SCOPE_TYPES or arg["role"] == "activity":
            continue
        if arg["role"] == "in" and frame and arg["kind"] == "STUDY":
            continue
        if REFERENCE.search(arg["text"]) or arg["text"].lower() in {"it", "they", "them"}:
            references.append(arg)
        else:
            explicit.append({key: arg[key] for key in ("kind", "text", "entity_ids")})
    if references:
        if len(references) != 1:
            return {"level": "UNRESOLVED", "method": "MF_SCOPE_AMBIGUOUS", "targets": explicit}
        reference = references[0]
        candidates = {}
        for fact in previous or earlier:
            if fact["polarity"] != "AFFIRMED" or fact["modality"] != "ASSERTED":
                continue
            for arg in fact["arguments"]:
                if (arg["role"] not in {"object", "patient", "on", "for"}
                        or arg["kind"] not in {None, "TARGET", reference["kind"]}):
                    continue
                if arg["kind"] in {None, "TARGET"} and not re.fullmatch(r"[A-Z][\w.-]*", arg["text"]):
                    continue
                target = {"kind": reference["kind"], "text": arg["text"], "entity_ids": arg["entity_ids"]}
                key = tuple(target["entity_ids"]) or (target["text"],)
                candidates[key] = (target, fact["sentence_id"])
        if len(candidates) != 1:
            return {"level": "UNRESOLVED", "method": "MF_SCOPE_AMBIGUOUS", "targets": explicit}
        target, evidence = next(iter(candidates.values()))
        method = "MF_SCOPE_ADJACENT_REFERENCE" if previous else "MF_SCOPE_PARAGRAPH_REFERENCE"
        return {"level": "LOCAL", "method": method,
                "targets": [*explicit, target], "support_ids": [evidence]}
    if explicit:
        group = any(re.match(r"^(?:all|every|each)\b", target["text"], re.I) for target in explicit)
        return {"level": "GROUP" if group else "LOCAL", "method": "MF_SCOPE_EXPLICIT_ARGUMENT", "targets": explicit}
    if frame:
        return {"level": "DOCUMENT", "method": "MF_SCOPE_EXPLICIT_STUDY", "targets": []}
    if setting_source:
        source = setting_source[0]
        if source["scope"]["level"] == "LOCAL":
            return {"level": "LOCAL", "method": "MF_SCOPE_ADJACENT_SETTING",
                    "targets": source["scope"]["targets"], "support_ids": [source["sentence_id"]]}
    return {"level": "UNRESOLVED", "method": "MF_SCOPE_UNRESOLVED", "targets": []}


def extract_sentence(row, mentions, previous, earlier):
    for token in row.span:
        action, rule, repaired = verbal_frame(token)
        if rule == "MF_CITED_TRAIN" and not tm.AUTHOR_CUE.search(row.raw_text[:token.idx - row.parse_start]):
            continue
        if not action and not (token.lemma_ in SUPPORT and token.pos_ == "VERB"):
            continue
        pairs = [(arg, role) for arg, role in local_arguments(token, repaired) if arg in row.span]
        activity = next((arg for arg, role in pairs if role in {"object", "patient"} and arg.lemma_ in ACTIVITIES), None)
        if not action:
            if activity is None:
                continue
            action, rule = ACTIVITIES[activity.lemma_], "MF_NOMINAL_ACTIVITY"
            pairs.extend((arg, role_of(arg)) for arg in tm.arguments(activity) if arg.head.dep_ == "prep")
        if not pairs and action != "TUNE":
            continue
        passive = any(role == "patient" for _, role in pairs)
        args = []
        for arg, role in pairs:
            kind = None
            if arg.lemma_.lower() == "baseline":
                kind = "MODEL"
            elif action in {"TRAIN", "TUNE"} and role in {"object", "patient", "on"} and not arg.is_lower:
                kind = "DATASET" if role == "on" else "MODEL"
            elif action == "SPLIT" and role in {"object", "patient"}:
                kind = "DATASET"
            elif role in LIMITING_PREP and not arg.is_lower:
                # A proper name is a local qualifier even if its registry type is missing.
                kind = TYPES.get(arg.lemma_.lower(), "TARGET")
            if role == "subject" and action == "INSTRUCT":
                continue
            args.append(nominal(row, arg, mentions, "activity" if arg == activity else role, kind,
                                head_only=arg == repaired))
        frame = any(STUDY_FRAME.search(f"{arg['role']} {arg['text']}") for arg in args)
        actor, agent_text, actor_rule = actor_for(row, token, rule, repaired, passive, frame)
        if any(arg["role"] in {"from", "in", "by"} and tm.OUR_PRIOR.search(arg["text"]) for arg in args):
            actor, actor_rule = tm.EXTERNAL, "MF_OWNER_PREVIOUS_STUDY"
        parameter, setting_source = (None, ())
        if token.lemma_ in {"test", "try", "set", "select", "choose", "fix", "configure"}:
            parameter, setting_source = parameter_arguments(row, token, args, previous, mentions, actor)
        setting = None
        values = []
        if token.lemma_ in {"test", "try"} and parameter:
            action, rule, setting = "SET", "MF_TESTED_SETTING", "TRIED"
        elif token.lemma_ == "try":
            continue
        elif action == "SET":
            if parameter or setting_source or token.lemma_ == "configure":
                setting = "SELECTED"
            else:
                continue
        if setting:
            if parameter:
                args.append({**parameter, "role": "parameter"})
            numeric_text = parameter["text"] if parameter else ""
            values = list(dict.fromkeys([match[0] for match in VALUE.finditer(numeric_text)] + [
                arg["text"] for arg in args if VALUE.fullmatch(arg["text"])
                or setting == "SELECTED" and arg["role"] in {"to", "as"} and arg["kind"] is None
            ]))
        polarity, mode = assertion(token, repaired, rule, activity)
        scope = scope_for(args, frame, previous, earlier, setting_source)
        if any(child.lower_ == "instead" for child in token.children):
            scope["override"] = True
        audience = None
        if action == "INSTRUCT":
            recipient = [(arg, role) for arg, role in pairs if role in {"object", "patient", "to"}]
            if any(arg.lemma_.lower() in ACTORS for arg, _ in recipient):
                audience = "HUMAN"
            elif any(TYPES.get(arg.lemma_.lower()) == "MODEL" or arg.lower_ == "llm" for arg, _ in recipient):
                audience = "MODEL"
            elif token.lemma_ in {"ask", "tell", "request"}:
                continue
            else:
                audience = "UNRESOLVED"
            for child in token.children:
                if child.dep_ in {"xcomp", "ccomp"}:
                    bounds = located(row, child.left_edge, child.right_edge)
                    args.append({"role": "instruction", "kind": None, "entity_ids": [], **bounds})
        trigger = located(row, token.nbor(-2), token) if rule == "MF_FINE_TUNE" else located(row, token)
        support = list(dict.fromkeys([*scope.get("support_ids", ()), *(item["sentence_id"] for item in setting_source)]))
        yield {
            "fact_id": f"{row.sentence_id}:{trigger['start']}:{action}", "action": action,
            "sentence_id": row.sentence_id, "predicate": trigger, "lemma": token.lemma_, "arguments": args,
            "actor": actor, "agent_text": agent_text, "actor_rule_id": actor_rule,
            "polarity": polarity, "modality": mode, "voice": "PASSIVE" if passive else "ACTIVE",
            "scope": scope, "setting_status": setting, "setting_values": values,
            "setting_source_fact_id": setting_source[0]["fact_id"] if setting_source else None,
            "audience": audience, "rule_id": rule, "evidence_ids": [row.sentence_id, *support],
            "spans": [vars(span) for span in row.sources],
        }


def extract_facts(document):
    """Extract auditable candidate facts without changing S1 criterion decisions."""
    mentions = defaultdict(list)
    for entity in document.entity_registry["entities"]:
        for item in entity["mentions"]:
            mentions[item["sentence_id"]].append((item["sentence_start"], item["sentence_end"],
                                                  entity["type"], entity["entity_id"]))
    facts = []
    previous, earlier = [], []
    paragraph = None
    for row in document.sentences:
        if row.paragraph_id != paragraph or row.kind == "references" or BACKGROUND.search(row.section):
            previous, earlier = [], []
        paragraph = row.paragraph_id
        if row.kind == "references" or BACKGROUND.search(row.section):
            continue
        earlier, previous = previous, list(extract_sentence(row, mentions[row.sentence_id], previous, earlier))
        facts.extend(previous)
    return facts
