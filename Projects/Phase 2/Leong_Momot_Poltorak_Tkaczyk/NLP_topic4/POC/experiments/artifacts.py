"""Experimental, per-artifact evidence for D-a and D-b."""
from collections import defaultdict
import hashlib
import re

import attribution as tm
from artifact_sources import (DEPENDS_ON_SUPPLEMENT, RELEASE, VERSION_TOKEN, bibliography, pointers, resolve_pointer)
from entities import HEAD_TYPES, normalize_name, token_is_name
from methodology import assertion, located

KINDS = {"DATASET", "MODEL"}
KINDS_BY_NOUN = {head: kind for kind in KINDS for head in HEAD_TYPES[kind].split()}
USE_ACTIONS = {"USE", "TRAIN", "EVALUATE", "INFERENCE", "INITIALIZE", "COMPARE"}
ARTIFACT_ROLES = {"object", "patient", "on", "with", "using", "against", "from"}
CONTRIBUTION_ROLES = {"object", "patient"}
VERSION = re.compile(rf"\b({VERSION_TOKEN}|(?:base|large|small))\b", re.I)
EXPLICIT_VERSION = re.compile(rf"\s+(?:(?:dataset|corpus|model|encoder)\s+)?({VERSION_TOKEN})(?![\w./])", re.I)
PRETRAINED = re.compile(r"\b(?:pre[- ]?trained|pre[- ]?trained weights)\b", re.I)
SCRATCH = re.compile(r"\bfrom scratch\b", re.I)
EXISTING = re.compile(r"\b(?:existing|public(?:ly available)?|external|off[- ]the[- ]shelf|published)\b", re.I)
ARCHITECTURE = re.compile(r"\barchitecture\b", re.I)
TOKENIZER = re.compile(r"\btokeniz(?:er|ers|ation)\b", re.I)
DEICTIC = re.compile(r"\b(?:this|that|these|those|the same)\s+(?:the\s+)?", re.I)
ORIGIN_VERBS = {"introduce", "release", "publish", "distribute", "provide", "create"}
MAIN = re.compile(r"\b(?:main|primary)\s+(?:results|experiments?|evaluation|comparisons?|benchmark)\b", re.I)
RESULTS = re.compile(r"^(?:(?:main|experimental) )?results?$", re.I)
COMPARISON_SECTION = re.compile(r"\b(?:related work|background|literature review|prior work)\b", re.I)
RELATION_END = re.compile(r"\s+(?:from|with|on|by|using|via|for)\s+", re.I)
NAMED = re.compile(r"[A-Za-z][\w]*(?:[-./][\w]+)*")
QUALIFIED_NOUN = re.compile(r"\s*(?:[,;]\s*)?(?:(?:dataset|corpus|benchmark|model|encoder|decoder|"
                            r"checkpoint|architecture|pre[- ]?trained|weights|release|version)\b\s*)*"
                            rf"(?:(?:{VERSION_TOKEN})\s*)?"
                            r"(?:(?:is\s+)?(?:available\s+(?:at|from)|released\s+(?:at|by|in)))?\s*\(?\s*",
                            re.I)
COORDINATED = re.compile(r"\s*,?\s*(?:(?:and|or)\s+|,\s*)?(?:(?:the|a)\s+)?", re.I)


def exact_name(text):
    return re.compile(r"(?<![\w/.-])" + re.escape(text) + r"(?![\w/-]|\.\d)")


def name_in(row, start, end):
    """Reuse the entity name-shape heuristic on a known grammatical argument."""
    text = row.raw_text[start:end]
    for match in NAMED.finditer(text):
        left, right = start + match.start(), start + match.end()
        core = [tok for tok in row.span if tok.idx - row.parse_start >= left
                and tok.idx + len(tok) - row.parse_start <= right]
        document_name = re.match(r"\s+(?:architecture|dataset|model)\b", text[match.end():])
        if (core and (token_is_name(core[0]) or match[0][0].isupper() and document_name) and not (
            core[0].i == row.span.start and core[0].text.lower() in {"this", "that", "the", "we"}
        )):
            return normalize_name(match[0]), left, right
    return None, start, end


def mention_at(row, start, end):
    return {"text": row.raw_text[start:end], "sentence_id": row.sentence_id, "section": row.section,
            "sentence_start": start, "sentence_end": end, "spans": [vars(span) for span in row.pdf_spans(start, end)]}


def qualifier(text, name):
    tail = text
    if name and (match := exact_name(name).search(text)):
        tail = text[match.start():]
    match = VERSION.search(tail)
    if not match:
        return None
    return re.sub(r"\s+", " ", match[1]).strip().lower()


def typed_mood(fact):
    return (fact["actor"] == tm.CURRENT and fact["polarity"] == "AFFIRMED"
            and fact["modality"] == "ASSERTED")


def extra_actions(row):
    """Project two artifact-specific frames without modifying the Stage 2 facts."""
    for token in row.span:
        action = {"initialize": "INITIALIZE", "initialise": "INITIALIZE", "load": "INITIALIZE",
                  "compare": "COMPARE"}.get(token.lemma_) if token.pos_ == "VERB" else None
        repair = (token.lemma_ == "tune" and token.i >= row.span.start + 2
                  and token.doc[token.i - 2:token.i].text.lower() == "fine-"
                  and row.span.root.lower_ == "we")
        if not action and not repair:
            continue
        actor = tm.discourse_agent(token) if not repair else row.span.root
        start = token.idx - row.parse_start
        owner = tm.CURRENT if actor is not None and actor.lower_ in {"we", "us"} else tm.UNKNOWN
        if any(tm.OUR_PRIOR.search(tm.phrase(arg)) for arg in tm.arguments(token)
               if arg.head.dep_ == "prep") or any(
            child.dep_ == "advmod" and tm.PRIOR.fullmatch(child.text) for child in token.children
        ):
            owner = tm.EXTERNAL
        polarity, modality = assertion(token, None, "DA_ARTIFACT_FRAME", None)
        trigger = located(row, token)
        args = []
        if repair:
            suffix = re.match(r"\s+([A-Z][\w]*(?:[-./][\w]+)+)", row.raw_text[start + len(token):])
            if not suffix:
                continue
            left = start + len(token) + suffix.start(1)
            args.append({"role": "object", "kind": "MODEL", "entity_ids": [],
                         "start": left, "end": left + len(suffix[1])})
            start = token.doc[token.i - 2].idx - row.parse_start
            trigger = located(row, token.nbor(-2), token)
        else:
            for arg in tm.arguments(token):
                role = arg.head.lower_ if arg.head.dep_ in {"prep", "agent"} else "object"
                if arg.dep_ in tm.SUBJECT or role not in (
                    {"with", "from", "object"} if action == "INITIALIZE" else {"against", "with", "to"}
                ):
                    continue
                if action == "COMPARE" and re.search(r"\b(?:reported|published|results?)\b",
                                                     " ".join(part.text for part in arg.subtree), re.I):
                    continue
                if arg not in row.span:
                    continue
                left = max(0, arg.left_edge.idx - row.parse_start)
                right = min(len(row.raw_text), arg.right_edge.idx + len(arg.right_edge) - row.parse_start)
                if left >= right:
                    continue
                if token.lemma_ == "load" and not re.search(
                    r"\b(?:weights|checkpoint|pretrained|model|encoder)\b", row.raw_text[left:right], re.I
                ):
                    continue
                if action == "INITIALIZE" and role == "object" and token.lemma_ != "load":
                    role = "destination"
                args.append({"role": role, "kind": "MODEL" if action == "INITIALIZE" else None,
                             "entity_ids": [], "start": left, "end": right})
        if args:
            for arg in args:
                arg.update(mention_at(row, arg["start"], arg["end"]))
            yield {"fact_id": f"{row.sentence_id}:{start}:{action or 'TRAIN'}:artifact",
                   "sentence_id": row.sentence_id, "action": action or "TRAIN", "actor": owner,
                   "polarity": polarity, "modality": modality, "arguments": args, "rule_id": "DA_ARTIFACT_FRAME",
                   "predicate": trigger, "evidence_ids": [row.sentence_id],
                   "spans": [vars(span) for span in row.sources]}


def artifact_arguments(row, fact):
    links = [(start, end) for start, end, kind, _ in pointers(row.raw_text) if kind in {"URL", "DOI"}]
    arguments = []
    for arg in sorted(fact["arguments"], key=lambda arg: arg["start"]):
        if any(start <= arg["start"] < end for start, end in links):
            continue
        end = next((start for start, _ in links if arg["start"] < start < arg["end"]), arg["end"])
        while end > arg["start"] and row.raw_text[end - 1].isspace():
            end -= 1
        arguments.append({**arg, "end": end})
    continuations = {}
    for left, right in zip(arguments, arguments[1:]):
        # A parser can split "on the public Atlas dataset" into a named
        # prepositional object and a bare nominal argument of the same verb.
        between = row.raw_text[left["end"]:right["start"]]
        text = row.raw_text[right["start"]:right["end"]]
        if (left["role"] in ARTIFACT_ROLES and left["kind"] not in KINDS and right["role"] == "object"
                and right["kind"] in KINDS and left["end"] <= right["start"] and not between.strip()
                and text.lower() in KINDS_BY_NOUN and name_in(row, left["start"], left["end"])[0]):
            continuations[left["start"]] = right
    skipped = {right["start"] for right in continuations.values()}
    for arg in arguments:
        if arg["start"] in skipped:
            continue
        if continuation := continuations.get(arg["start"]):
            arg = {**arg, "end": continuation["end"], "kind": continuation["kind"]}
        if arg["role"] not in ARTIFACT_ROLES | {"to", "destination"}:
            continue
        if not 0 <= arg["start"] < arg["end"] <= len(row.raw_text):
            continue
        text = row.raw_text[arg["start"]:arg["end"]]
        if arg["kind"] in KINDS or arg["kind"] is None or ARCHITECTURE.search(text):
            yield arg
        elif arg["kind"] == "TARGET":
            yield arg
        if fact["action"] != "CREATE" or arg["role"] not in CONTRIBUTION_ROLES:
            continue
        # Reuse the parse for inputs attached to the new artifact's noun phrase.
        for token in row.span:
            start = token.idx - row.parse_start
            if (arg["start"] <= start < arg["end"] and token.dep_ == "pobj" and token.head.lower_ == "from"
                    and arg["start"] <= token.head.head.idx - row.parse_start < start):
                yield {"role": "from", "kind": arg["kind"], "entity_ids": [],
                       "start": token.left_edge.idx - row.parse_start,
                       "end": token.right_edge.idx + len(token.right_edge) - row.parse_start}


def projection(document, rows):
    artifacts = {}
    locations = defaultdict(list)
    names = defaultdict(set)

    def put(artifact_id, entity_id, name, kind, version, mention):
        if artifact_id not in artifacts:
            artifacts[artifact_id] = {
                "artifact_id": artifact_id, "entity_id": entity_id, "name": name, "type": kind, "version": version,
                "roles": [], "aliases": [name] if name else [], "mentions": [], "facts": [], "sources": [],
                "signals": [],
            }
        item = artifacts[artifact_id]
        location = (mention["sentence_id"], mention["sentence_start"], mention["sentence_end"])
        if (artifact_id, *location[1:]) not in locations[location[0]]:
            item["mentions"].append(mention)
            locations[location[0]].append((artifact_id, *location[1:]))
        if name:
            names[name].add(artifact_id)
        return item

    for entity in document.entity_registry["entities"]:
        if entity["type"] not in KINDS:
            continue
        registry_name = entity["canonical_name"] if entity["identity_rule"] == "ENT_EXACT_TYPED_NAME" else None
        for mention in entity["mentions"]:
            name = registry_name
            if not name and DEICTIC.match(mention["text"]):
                continue
            row = rows[mention["sentence_id"]]
            if name:
                # The registry can name the final token of a hyphenated release.
                whole = re.search(r"\b[A-Z][\w]*(?:[-./][\w]+)*-" + re.escape(name) + r"\b", mention["text"])
                if whole:
                    name = normalize_name(whole[0])
            version = qualifier(mention["text"], name)
            if name and not version:
                suffix = EXPLICIT_VERSION.match(row.raw_text[mention["sentence_end"]:])
                version = suffix[1].lower() if suffix else None
            artifact_id = f"{entity['entity_id']}@{version}" if version and version not in (name or "").lower() else entity["entity_id"]
            item = put(artifact_id, entity["entity_id"], name, entity["type"], version, mention)
            item["roles"] = sorted(set(item["roles"]) | set(mention["roles"]))
            if registry_name and registry_name not in item["aliases"]:
                item["aliases"].append(registry_name)

    frames = [fact for row in rows.values() for fact in extra_actions(row)]
    facts = [*document.methodology_facts, *frames]
    for fact in facts:
        if fact["action"] not in USE_ACTIONS | {"CREATE"}:
            continue
        row = rows[fact["sentence_id"]]
        derived = fact["action"] == "CREATE" and any(arg["role"] == "from" for arg in artifact_arguments(row, fact))
        for arg in artifact_arguments(row, fact):
            start, end = arg["start"], arg["end"]
            text = row.raw_text[start:end]
            if DEICTIC.match(text) or arg["role"] in {"from", "with", "using"} and text.casefold() == "scratch":
                continue
            kind = arg["kind"] if arg["kind"] in KINDS else None
            if ARCHITECTURE.search(text):
                kind = "MODEL"
            if PRETRAINED.search(text) and re.search(r"\b(?:weights|checkpoint)\b", text, re.I):
                kind = "MODEL"
            if kind is None and (fact["action"] == "TRAIN" and arg["role"] == "on"):
                kind = "DATASET"
            if kind is None and fact["action"] == "INITIALIZE":
                kind = "MODEL"
            link_end = start + match.start() if (match := RELATION_END.search(text)) else end
            name, left, right = name_in(row, start, link_end)
            if name and not kind and fact["action"] == "CREATE" and arg["role"] == "from":
                kind = next((item["kind"] for item in fact["arguments"] if item["role"] == "object"), None)
            version = qualifier(row.raw_text[start:link_end], name) if name else None
            if name and not version and (suffix := EXPLICIT_VERSION.match(row.raw_text[link_end:])):
                version = suffix[1].lower()

            # Prefer the existing mention and registry ID at the argument's head.
            local = {key for key, a, b in locations[row.sentence_id] if start <= a < link_end and b > start
                     and (not kind or artifacts[key]["type"] == kind)}
            if not local and re.fullmatch(VERSION_TOKEN, text, re.I):
                local = {key for key, _, stop in locations[row.sentence_id] if stop <= start
                         and artifacts[key]["version"] == text.lower()
                         and not row.raw_text[stop:start].strip()}
            if len(local) == 1 and not (name and any(artifacts[key]["name"] not in {None, name} for key in local)):
                item = artifacts[next(iter(local))]
                if name and not item["name"]:
                    item["name"] = name
                    item["aliases"].append(name)
                    names[name].add(item["artifact_id"])
            else:
                compatible = {key for key in names.get(name, ()) if
                              (not kind or artifacts[key]["type"] in {None, kind})
                              and (not version or artifacts[key]["version"] == version)}
                if len(compatible) == 1 and (version or artifacts[next(iter(compatible))]["version"] is None):
                    artifact_id = next(iter(compatible))
                elif not name and not kind:
                    continue
                else:
                    # Bare argument candidates retain exact surface forms. No inferred aliases are created.
                    key = f"{name}:{version}" if name else f"{row.sentence_id}:{start}-{link_end}"
                    if name and names.get(name):
                        key = f"{key}:{kind or row.sentence_id}"
                    artifact_id = "arg-" + hashlib.sha256(f"{document.paper_id}:{key}".encode()).hexdigest()[:20]
                item = put(artifact_id, artifacts.get(artifact_id, {}).get("entity_id"), name, kind, version,
                           mention_at(row, start, link_end))
            # The argument span may include a non-artifact modifier such as 'from MNLI'.
            # Keep a narrower attachment anchor beside the original registry locator.
            attach_start, attach_end = (left, right) if name else (start, link_end)
            anchor = (item["artifact_id"], attach_start, attach_end)
            if anchor not in locations[row.sentence_id]:
                locations[row.sentence_id].append(anchor)
            item["facts"].append({"fact_id": fact["fact_id"], "sentence_id": row.sentence_id,
                                  "action": fact["action"], "role": arg["role"], "actor": fact["actor"],
                                  "polarity": fact["polarity"], "modality": fact["modality"],
                                  "rule_id": fact["rule_id"], "spans": mention_at(row, start, link_end)["spans"]})
            if kind and not item["type"]:
                item["type"] = kind
            scoped = row.raw_text[start:link_end]
            signals = []
            if ARCHITECTURE.search(scoped):
                signals.append("ARCHITECTURE")
            if TOKENIZER.search(scoped):
                signals.append("TOKENIZER")
            if PRETRAINED.search(scoped) or fact["action"] == "TRAIN" and arg["role"] in CONTRIBUTION_ROLES and (
                re.search(r"fine[- ]?tun", fact["predicate"]["text"], re.I)
            ):
                if typed_mood(fact) and arg["role"] != "destination":
                    signals.append("PRETRAINED")
            if EXISTING.search(scoped):
                signals.append("EXISTING")
            if typed_mood(fact):
                if fact["action"] == "CREATE":
                    signals.append("EXISTING" if arg["role"] == "from" else "DERIVED" if derived else "NEW")
                    if arg["role"] == "from":
                        signals.append("USE")
                elif fact["action"] != "COMPARE" and arg["role"] != "destination":
                    signals.append("USE")
                if fact["action"] == "TRAIN" and arg["role"] in CONTRIBUTION_ROLES and any(
                    part["role"] == "from" and row.raw_text[part["start"]:part["end"]].lower() == "scratch"
                    for part in fact["arguments"]
                ):
                    signals.extend(("SCRATCH", "NEW"))
                if not COMPARISON_SECTION.search(row.section) and (
                    fact["action"] == "COMPARE" or MAIN.search(row.raw_text) or (
                        fact["action"] == "EVALUATE" and RESULTS.fullmatch(row.section)
                    )
                ):
                    signals.append("CENTRAL")
            item["signals"].extend({"code": code, "sentence_id": row.sentence_id, "fact_id": fact["fact_id"]}
                                   for code in signals)
    return artifacts, locations, names, put, frames


def source_targets(row, start, locations, previous, artifacts):
    # Work with the nearest grammatical mention for each artifact before the pointer.
    local = {}
    for key, left, right in locations[row.sentence_id]:
        if right <= start and (key not in local or right > local[key][1]):
            local[key] = (left, right)
    nearest = sorted(local, key=lambda key: (-local[key][1], -local[key][0], key))
    if nearest:
        key = nearest[0]
        left, right = local[key]
        gap = row.raw_text[right:start]
        if QUALIFIED_NOUN.fullmatch(gap):
            together = [key]
            for other in nearest[1:]:
                other_left, other_right = local[other]
                if (other_right == right and other_left == left
                        or other_right < left and COORDINATED.fullmatch(row.raw_text[other_right:left])):
                    together.append(other)
                    left = other_left
                else:
                    break
            return together, "DA_ADJACENT_POINTER", None

    for token in row.span:
        position = token.idx - row.parse_start
        if not (token.lemma_ in ORIGIN_VERBS and token.pos_ == "VERB" and position < start):
            continue
        trail = row.raw_text[position + len(token):start]
        # An intervening object or method makes the citation's association unsafe.
        creator = any(arg.head.lower_ == "by"
                      and (end := arg.idx + len(arg) - row.parse_start) <= start
                      and not row.raw_text[end:start].strip() for arg in tm.arguments(token))
        if not creator and not re.fullmatch(r"\s*(?:(?:by|in|from|at|as)\s+)?", trail, re.I):
            continue
        args = [arg for arg in tm.arguments(token) if arg.dep_ in tm.SUBJECT or arg.dep_ in {"dobj", "obj"}]
        attached = {key for key, left, right in locations[row.sentence_id] if right <= position
                    and any(left <= arg.idx - row.parse_start < right or
                            arg.left_edge.idx - row.parse_start <= left <= arg.idx - row.parse_start
                            for arg in args)}
        if attached:
            return sorted(attached), "DA_EXPLICIT_PROVENANCE", None
        for arg in args:
            kind = KINDS_BY_NOUN.get(arg.lemma_.lower())
            if not kind or not DEICTIC.match(tm.phrase(arg)) or previous is None:
                continue
            candidates = {key for key, _, _ in locations[previous.sentence_id]
                          if artifacts[key]["type"] in {None, kind}}
            if candidates:
                return sorted(candidates), "DA_ADJACENT_PROVENANCE", kind
    if previous is not None:
        for token in row.span:
            kind = KINDS_BY_NOUN.get(token.lemma_.lower())
            end = token.idx + len(token) - row.parse_start
            if kind and end <= start and not row.raw_text[end:start].strip() and DEICTIC.match(tm.phrase(token)):
                candidates = {key for key, _, _ in locations[previous.sentence_id]
                              if artifacts[key]["type"] in {None, kind}}
                if candidates:
                    return sorted(candidates), "DA_ADJACENT_REFERENT", kind
    return [], "DA_NO_LOCAL_ARTIFACT_LINK", None


def source_record(row, start, end, kind, status, references, link_rule, resolve_rule):
    return {"text": row.raw_text[start:end], "kind": kind, "status": status, "reference_ids": references,
            "sentence_id": row.sentence_id, "spans": [vars(span) for span in row.pdf_spans(start, end)],
            "rule_ids": [link_rule, resolve_rule]}


def link_sources(document, rows, artifacts, locations, names, put):
    entries, index, available = bibliography(document)
    unattached, missing = [], []
    embedded_supplement = any(block.kind == "appendix" and "supplement" in block.section.casefold()
                              for block in document.blocks)
    unique_names = {name: next(iter(keys)) for name, keys in names.items() if len(keys) == 1}
    name_pattern = None
    if unique_names:
        alternatives = "|".join(re.escape(name) for name in sorted(unique_names, key=lambda name: (-len(name), name)))
        name_pattern = re.compile(r"(?<![\w/.-])(?:" + alternatives + r")(?![\w/-]|\.\d)")
    # Exact mentions can share evidence across sections. The registry remains the identity authority.
    if name_pattern:
        for row in rows.values():
            for match in name_pattern.finditer(row.raw_text):
                key = unique_names[match[0]]
                item = artifacts[key]
                if any(existing == key and left <= match.start() < right for existing, left, right in locations[row.sentence_id]):
                    continue
                suffix = EXPLICIT_VERSION.match(row.raw_text[match.end():])
                if suffix and qualifier(suffix[0], None) != item["version"]:
                    continue
                if not suffix and item["version"] and not qualifier(item["name"], item["name"]):
                    continue
                put(key, item["entity_id"], item["name"], item["type"], item["version"],
                    mention_at(row, match.start(), match.end()))

    previous = None
    for row in rows.values():
        text = row.raw_text
        if previous is not None and previous.paragraph_id != row.paragraph_id:
            previous = None
        if not embedded_supplement and DEPENDS_ON_SUPPLEMENT.search(" ".join(text.split())):
            keys = sorted({key for key, _, _ in locations[row.sentence_id]})
            record = source_record(row, 0, len(text), "SUPPLEMENT", "UNAVAILABLE", [],
                                   "DA_EXPLICIT_SUPPLEMENT", "DA_OUTSIDE_PDF_CACHE")
            missing.append({**record, "artifact_ids": keys})
            for key in keys:
                artifacts[key]["sources"].append(record)
        for start, end, kind, keys in pointers(text):
            targets, link_rule, kind_hint = source_targets(row, start, locations, previous, artifacts)
            if not targets:
                if locations[row.sentence_id]:
                    unattached.append(source_record(row, start, end, kind, "UNRESOLVED", [],
                                                    link_rule, "DA_POINTER_NOT_ATTACHED"))
                continue
            status, refs, resolve_rule = resolve_pointer(kind, keys, index, available)
            if len(targets) > 1:
                status, resolve_rule = "AMBIGUOUS", "DA_COMPETING_ARTIFACTS"
            record = source_record(row, start, end, kind, status, refs, link_rule, resolve_rule)
            for key in targets:
                item = artifacts[key]
                item["sources"].append({**record, "candidate_artifact_ids": targets})
                if kind_hint and len(targets) == 1 and not item["type"]:
                    item["type"] = kind_hint
                if status == "ASSIGNED" and link_rule.endswith("PROVENANCE"):
                    item["signals"].append({"code": "EXISTING", "sentence_id": row.sentence_id, "fact_id": None})
        for release in RELEASE.finditer(text):
            candidates = [(key, left, right) for key, left, right in locations[row.sentence_id]
                          if left == release.end() and artifacts[key]["name"] and artifacts[key]["version"]]
            keys = {key for key, _, _ in candidates}
            if len(keys) == 1:
                key, _, end = max(candidates, key=lambda item: item[2])
                suffix = EXPLICIT_VERSION.match(text[end:])
                if suffix:
                    end += suffix.end()
                artifacts[key]["sources"].append(source_record(
                    row, release.start(), end, "NAMED_RELEASE", "ASSIGNED", [],
                    "DA_EXPLICIT_NAMED_RELEASE", "DA_RELEASE_AS_STATED"
                ))
        # Explicit definitional apposition can type a name without an external name list.
        for key, left, right in locations[row.sentence_id]:
            definition = re.match(r"\s*(?:is|was)\s+(?:a|an|the)\s+(?:[a-z]+\s+)?"
                                  r"(dataset|corpus|benchmark|model|encoder)\b", text[right:], re.I)
            if definition and not artifacts[key]["type"]:
                artifacts[key]["type"] = KINDS_BY_NOUN[definition[1].lower()]
        previous = row
    return entries, unattached, missing


def assess_artifact(item):
    signals = {signal["code"] for signal in item["signals"]}
    source_states = {source["status"] for source in item["sources"]}
    source = next((state for state in ("ASSIGNED", "AMBIGUOUS", "UNAVAILABLE", "UNRESOLVED")
                   if state in source_states), "UNRESOLVED")
    created = signals & {"NEW", "DERIVED"}
    external = bool(signals & {"PRETRAINED", "EXISTING"}) or (
        source == "ASSIGNED" and bool(item["name"]) and not created
    )
    if len(created) > 1 or created and external:
        origin = "UNRESOLVED"
    elif created:
        origin = next(iter(created))
    else:
        origin = "EXISTING" if external else "UNRESOLVED"
    weights = signals & {"PRETRAINED", "ARCHITECTURE", "SCRATCH"}
    weights = next(iter(weights)) if len(weights) == 1 else "UNRESOLVED"
    reasons = []
    if not item["type"]:
        reasons.append("DA_ARTIFACT_TYPE_UNRESOLVED")
    if not item["name"]:
        reasons.append("DA_UNNAMED_ARTIFACT")
    if "USE" not in signals:
        reasons.append("DA_CURRENT_USE_UNRESOLVED")
    if origin == "UNRESOLVED":
        reasons.append("DA_ORIGIN_UNRESOLVED")
    if "CENTRAL" not in signals:
        reasons.append("DA_MAIN_RESULTS_ROLE_UNRESOLVED")
    if item["type"] == "MODEL" and weights == "UNRESOLVED":
        reasons.append("DA_PRETRAINED_WEIGHTS_UNRESOLVED")
    if not item["sources"]:
        reasons.append("DA_NO_ATTACHED_SOURCE")
    if source != "ASSIGNED" and item["sources"]:
        reasons.append("DA_SOURCE_" + source)
    if "TOKENIZER" in signals or origin in {"NEW", "DERIVED"} or (
        item["type"] == "MODEL" and weights in {"ARCHITECTURE", "SCRATCH"}
    ):
        qualification = "OUT_OF_SCOPE"
    elif (item["type"] in KINDS and {"USE", "CENTRAL"} <= signals and origin == "EXISTING"
          and (item["type"] == "DATASET" or weights == "PRETRAINED")):
        qualification = "QUALIFIED"
    else:
        qualification = "UNRESOLVED"
    item.update(origin=origin, weights=weights if item["type"] == "MODEL" else None,
                use="SUPPORTED" if "USE" in signals else "UNRESOLVED",
                centrality="SUPPORTED" if "CENTRAL" in signals else "UNRESOLVED",
                qualification=qualification, source_status=source, reasons=reasons)


def inspect_artifacts(document):
    """Use one S1 document parse and keep inventory coverage explicitly unverified."""
    rows = {row.sentence_id: row for row in document.sentences if row.kind != "references"}
    artifacts, locations, names, put, frames = projection(document, rows)
    entries, unattached, missing = link_sources(document, rows, artifacts, locations, names, put)
    for artifact in artifacts.values():
        assess_artifact(artifact)
    details = {}
    for detail, kind in (("D-a", "DATASET"), ("D-b", "MODEL")):
        candidates = [item for item in artifacts.values() if item["type"] in {kind, None}]
        covered = [item for item in candidates if item["qualification"] == "QUALIFIED"]
        details[detail] = {"status": "UNCLEAR", "coverage": "UNVERIFIED",
                           "artifact_ids": [item["artifact_id"] for item in candidates],
                           "qualified_ids": [item["artifact_id"] for item in covered],
                           "qualified_with_source_ids": [item["artifact_id"] for item in covered
                                                         if item["source_status"] == "ASSIGNED"]}
    return {"artifacts": list(artifacts.values()), "details": details, "reference_entries": entries,
            "artifact_frames": frames,
            "unattached_pointers": unattached, "unavailable_material": missing}
