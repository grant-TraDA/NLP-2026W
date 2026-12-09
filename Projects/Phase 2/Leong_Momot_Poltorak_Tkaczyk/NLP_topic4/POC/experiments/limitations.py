"""Sentence-level recognition of concrete self-acknowledged limitations in NLP."""
import re

import attribution as tm
from document_analysis import DocumentAnalysis, load_parser
from limitation_zones import CITATION, CONTRAST, ENUMERATION, introductory, zone_rules

GROUPS = ("zones", "source_exclusions", "lexical", "syntax", "context", "nlp_exclusions", "attribution")
OWN = re.compile(r"\b(?:we|our|ours|this (?:paper|work|study|approach|model|dataset|evaluation|method|system))\b", re.I)
OTHER = re.compile(
    r"\b(?:prior|previous|existing|earlier|other|related)\s+(?:work|research|studies|"
    r"methods?|systems?|models?|approaches|datasets?|benchmarks?|evaluations?)\b|\b(?:they|their)\b",
    re.I,
)
ANAPHORA = re.compile(r"^(?:it|this|these|the (?:model|method|approach|dataset|system|evaluation))\b", re.I)
ASPECT = re.compile(
    r"\b(?:data(?:sets?)?|corpora|corpus|benchmarks?|samples?|examples?|training|tests?|"
    r"languages?|English|multilingual|low-resource|domains?|genres?|models?|systems?|methods?|"
    r"approach(?:es)?|tasks?|metrics?|evaluat\w*|experiments?|annotat\w*|labels?|"
    r"generaliz\w*|robust\w*|bias\w*|performance|accuracy|recall|precision|errors?|"
    r"compute|memory|latency|GPUs?|tokens?|context|parameters?|inference|runtime|"
    r"manual|human|costs?|resources?|devices?|seeds?|reproduc\w*|prompts?|modalit\w*|"
    r"fairness|privacy|coverage|out.of.distribution|hallucinat\w*)\b", re.I,
)
FUTURE = re.compile(
    r"\b(?:future (?:work|research|studies)|in (?:the )?future|leave .{1,100} for future|"
    r"(?:plan|intend|aim|hope) to|will (?:explore|investigate|evaluate|extend|address|test)|"
    r"(?:could|would) (?:explore|investigate|evaluate|extend|address|test)|"
    r"(?:should|could|would|may) (?:be )?(?:explore[ds]?|investigat\w*|evaluat\w*|extend\w*|address\w*|test\w*))\b",
    re.I,
)
MITIGATION = re.compile(
    r"\b(?:despite|nevertheless|nonetheless|mitigat\w*|alleviat\w*|addressed this|still (?:achieve|perform)|"
    r"(?:remain|remains|is|are) (?:competitive|robust|effective|comparable))\b", re.I,
)
REPORTING = {"show", "report", "find", "note", "observe", "claim", "argue", "suggest", "demonstrate"}
CLAUSE = {"ROOT", "conj", "ccomp", "xcomp", "advcl", "relcl", "acl", "parataxis"}
SUBJECT = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
NEGATION = re.compile(r"\b(?:not|never|cannot|can not|unable to|no|lack(?:s|ed)?|without)\b|n['’]t\b", re.I)
NEGATED_ACTION = {
    "evaluate", "test", "measure", "compare", "validate", "assess", "analyze", "analyse", "cover",
    "support", "include", "consider", "handle", "generalize", "generalise", "capture", "process",
    "replicate", "reproduce", "release", "annotate", "scale", "apply", "account", "deploy",
}
FAILURE = re.compile(
    r"\b(?:struggl\w*|underperform\w*|degrad\w*|"
    r"(?:perform\w*|work\w*) (?:poorly|worse)|less (?:effective|accurate|robust|reliable)|"
    r"(?:poor|low|lower) (?:performance|accuracy|recall|coverage|reliability)|"
    r"fail\w* to|prone to|sensitive to|(?:introduc\w*|exhibit\w*|contain\w*) (?:a |systematic )?bias|"
    r"bias(?:ed)? (?:toward|against|in favor of)|(?:high|substantial|prohibitive) (?:memory|runtime|latency|cost)|"
    r"computationally (?:expensive|infeasible|costly))\b", re.I,
)
CONSTRAINT = re.compile(
    r"\b(?:(?:limited|restricted|confined) to|(?:require\w*|depend\w* on) (?:manual|human|"
    r"annotat\w*|substantial|large|multiple|expensive)|(?:small|limited|narrow) "
    r"(?:data\w*|corpus|sample|context|coverage|set|number|range)|"
    r"(?:English|monolingual|single[- ](?:language|domain|dataset|seed))[- ](?:only|specific)|English-specific)\b",
    re.I,
)
ONLY = re.compile(r"\b(?<!not )only\b|\b(?:solely|exclusively|single|one)\b", re.I)
SCOPE_ACTION = {"evaluate", "test", "train", "fine-tune", "finetune", "consider", "cover", "include", "contain",
                "support", "use", "collect", "annotate", "focus", "experiment", "run", "study"}
SCOPE_TARGET = re.compile(
    r"\b(?:data(?:sets?)?|corpus|corpora|benchmarks?|English|languages?|domains?|genres?|"
    r"tasks?|seeds?|metrics?|models?|modalit\w*|samples?|examples?|classes?|labels?)\b", re.I,
)
LACK = re.compile(r"\b(?:lack\w*|insufficient|absence of)\b", re.I)
MITIGATION_PREDICATES = {"mitigate", "alleviate", "compensate", "overcome", "offset", "resolve"}
FAILURE_COMPLEMENT = {"fail", "struggle", "unable", "inability"}
EXPLICIT_ISSUE = re.compile(
    r"\b(?:limitation|drawback|shortcoming|weakness|caveat)\b.{0,65}"
    r"\b(?:is|are|comes? from|arises? from|stems? from|due to)\b\s+(?:that\s+)?\S", re.I,
)
ZONE_DESCRIPTION = re.compile(
    r"\b(?:assum\w*|rely|relies|relied|depend\w*|focus(?:es|ed)? on)\b", re.I,
)
UNRESTRICTED = re.compile(r"\b(?:not|never)\s+(?:limited|restricted|confined) to\b", re.I)
COMPOUND_ONLY = re.compile(r"\b(?:\w+\s*-\s*only|only\s*-\s*\w+)\b", re.I)
COMPARATIVE_COST = re.compile(
    r"\b(?:require\w*|use\w*|consum\w*|need\w*|take\w*)\s+(?:\w+\s+){0,2}"
    r"(?:more|extra|additional|greater)\s+(?:\w+\s+){0,2}(?:memory|compute|time|resources|GPUs?|storage)\b",
    re.I,
)
PERSISTENT_ERRORS = re.compile(r"\b(?:errors?|bias\w*|noise)\b.{0,30}\b(?:persist\w*|remain\w*)\b", re.I)
ADDITIONAL_ASPECT = re.compile(r"\b(?:contexts|inputs?|outputs?|encoders?|decoders?|tokenizers?)\b", re.I)
FUTURE_FRAME = re.compile(r"^(?:as|for|in)\s+(?:future work|future research|future studies|the future)\b", re.I)
ACTIVE_SCOPE = re.compile(r"\b(?:limit|restrict|confine)\w*\s+(?:our|the)\s+\w+\s+to\b", re.I)


def clause_head(token):
    while True:
        if token.head == token:
            return token
        if token.dep_ in CLAUSE and token.pos_ in {"VERB", "AUX", "ADJ", "NOUN"}:
            if token.dep_ != "xcomp" or token.head.lemma_ not in FAILURE_COMPLEMENT:
                return token
        token = token.head


def subject_owner(pred, citations):
    """Resolve the actor of this predicate, with coordination/control inheritance."""
    for node in (pred, *pred.ancestors):
        subjects = [child for child in node.children if child.dep_ in SUBJECT]
        if subjects:
            subject = " ".join(child.text for item in subjects for child in item.subtree)
            if OTHER.search(subject) or CITATION.search(subject):
                return "other"
            if OWN.search(subject):
                if node != pred and node.lemma_ in REPORTING:
                    return "unknown"
                return "own"
            if citations and all(item.pos_ == "PROPN" for item in subjects):
                return "other"
            return ("named" if any(item.pos_ == "PROPN" and not ASPECT.fullmatch(item.text)
                                   for item in subjects) else "unknown")
        if node.dep_ not in {"conj", "xcomp", "advcl"}:
            break
    return "unknown"


def lexical_rules(text, tokens, in_zone, predicate=None):
    """Use regex cues plus lemmatized verb and POS checks for predicate families."""
    verbs = {token.lemma_.lower() for token in tokens if token.pos_ in {"VERB", "AUX"}}
    if not ASPECT.search(text) and not (predicate is not None and ADDITIONAL_ASPECT.search(text)):
        return []
    rules = []
    if (NEGATION.search(text) and verbs & NEGATED_ACTION) or LACK.search(text):
        rules.append("NLP_MISSING_CAPABILITY_OR_EVALUATION")
    scope_text = COMPOUND_ONLY.sub("", text) if predicate is not None else text
    if (CONSTRAINT.search(text) and not UNRESTRICTED.search(text)) or (
        ONLY.search(scope_text) and SCOPE_TARGET.search(text) and verbs & SCOPE_ACTION
    ) or (predicate is not None and ACTIVE_SCOPE.search(text) and not tm.NEGATED_REPORT.search(text)):
        rules.append("NLP_RESTRICTED_SCOPE")
    hallucination = ("hallucinate" in verbs if predicate is None else
                     predicate.lemma_ == "hallucinate" and predicate.tag_ != "VBN")
    if FAILURE.search(text) or hallucination or (predicate is not None and
                                                 (COMPARATIVE_COST.search(text) or PERSISTENT_ERRORS.search(text))):
        rules.append("NLP_FAILURE_OR_COST")
    if EXPLICIT_ISSUE.search(text):
        rules.append("NLP_EXPLICIT_CONCRETE_ISSUE")
    if in_zone and ZONE_DESCRIPTION.search(text):
        rules.append("NLP_ZONE_ASSUMPTION_OR_DEPENDENCY")
    return rules


def classify_baseline(row, section, zone, previous, enumerated, disabled):
    span, text = row.span, " ".join(row.raw_text.split())
    citation = bool(CITATION.search(text))
    intro = introductory(span)
    if section.casefold() in {"references", "bibliography", "acknowledgments", "acknowledgements"}:
        return False, ("NLP_NONRESEARCH_SECTION",)

    groups = {}
    if "syntax" in disabled:
        groups[span.root] = list(span)
    else:
        for token in span:
            groups.setdefault(clause_head(token), []).append(token)
    candidates, rejected = [], []
    for pred, tokens in groups.items():
        clause = " ".join(token.text for token in tokens if not token.is_space)
        owner = ("own" if OWN.search(clause) else "other" if OTHER.search(clause) else "unknown"
                 ) if "syntax" in disabled else subject_owner(pred, citation)
        features = lexical_rules(clause, tokens, zone) if "lexical" not in disabled else []
        # A specific limitation can be stated in the complement of an explicit limitation frame.
        if ("lexical" not in disabled and EXPLICIT_ISSUE.search(text) and ASPECT.search(clause)
                and any(node.lemma_ in {"limitation", "drawback", "shortcoming", "weakness", "caveat"}
                        for node in (*tokens, *pred.ancestors))):
            features.append("NLP_EXPLICIT_CONCRETE_ISSUE")
        if not features:
            continue
        if "nlp_exclusions" not in disabled:
            if owner == "other" or owner != "own" and OTHER.search(clause):
                rejected.append("NLP_OTHER_WORK")
                continue
            if FUTURE.search(clause) or (pred.dep_ in {"xcomp", "ccomp"} and FUTURE.search(text)):
                rejected.append("NLP_FUTURE_ONLY")
                continue
            if pred.lemma_ in MITIGATION_PREDICATES or re.match(r"^despite\b", clause, re.I):
                rejected.append("NLP_MITIGATION_WITHOUT_LIMIT")
                continue
        context = ("context" not in disabled and previous is not None
                   and previous.paragraph_id == row.paragraph_id
                   and OWN.search(previous.span.text) and not OTHER.search(previous.span.text)
                   and ANAPHORA.search(clause))
        if owner == "own":
            attribution = "NLP_OWN_LEXICAL" if "syntax" in disabled else "NLP_OWN_DEPENDENCY"
        elif context:
            attribution = "NLP_OWN_PREVIOUS_SENTENCE"
        elif (zone and owner == "unknown" and pred.dep_ != "relcl" and not OTHER.search(section)
              and (not citation or "source_exclusions" in disabled) and not OTHER.search(text)):
            attribution = "NLP_OWN_FROM_ZONE"
        else:
            continue
        candidates.extend((*features, attribution))

    if candidates:
        return True, tuple(dict.fromkeys(([zone] if zone else []) + candidates))
    reasons = list(rejected)
    if "source_exclusions" not in disabled:
        if intro:
            reasons.append("K18_INTRODUCTION_ONLY")
        if citation:
            reasons.append("K18_CITATION_WITHOUT_OWN_LIMIT")
        if zone and enumerated and CONTRAST.search(text):
            reasons.append("K18_CONTRAST_IN_ENUMERATION")
    if "nlp_exclusions" not in disabled:
        if OTHER.search(text) or OTHER.search(section):
            reasons.append("NLP_OTHER_WORK")
        if FUTURE.search(text):
            reasons.append("NLP_FUTURE_ONLY")
        if MITIGATION.search(text) or CONTRAST.search(text):
            reasons.append("NLP_MITIGATION_WITHOUT_LIMIT")
    return False, tuple(dict.fromkeys(([zone] if zone else []) + (reasons or [
        "NLP_NO_CONCRETE_OWN_LIMIT",
    ])))


def classify_attributed(row, section, zone, previous, prior_owner, enumerated, disabled):
    span, text = row.span, " ".join(row.raw_text.split())
    if section.casefold() in {"references", "bibliography", "acknowledgments", "acknowledgements"}:
        return False, ["NLP_NONRESEARCH_SECTION"], tm.Ownership(), "TEXTUAL", []
    context = ("context" not in disabled and previous is not None
               and previous.paragraph_id == row.paragraph_id)
    groups = {}
    for token in span:
        pred = span.root if "syntax" in disabled else clause_head(token)
        groups.setdefault(pred, []).append(token)
    clauses = {pred: " ".join(token.text for token in tokens if not token.is_space)
               for pred, tokens in groups.items()}
    owners = {}
    features = {}
    for pred, tokens in groups.items():
        clause = clauses[pred]
        features[pred] = lexical_rules(clause, tokens, zone, pred) if "lexical" not in disabled else []
        if "syntax" in disabled:
            owners[pred] = (tm.Ownership(tm.PREVIOUS, "TM00_PREVIOUS_AUTHOR_AGENT") if tm.OUR_PRIOR.search(clause)
                            else tm.Ownership(tm.CURRENT, "NLP_OWN_LEXICAL") if tm.FIRST_PERSON.search(clause)
                            else tm.Ownership(tm.EXTERNAL, "TM00_OTHER_AGENT") if OTHER.search(clause)
                            else tm.Ownership())
        else:
            owners[pred] = tm.resolve(
                pred, clause, span, row.raw_text, section, prior_owner if context else None,
                zone if features[pred] else None, context=context,
                source_exclusions="source_exclusions" not in disabled,
            )
        if pred.lemma_ in tm.RESOLUTION and tm.LIMITATION_OBJECT.search(clause):
            other_issue = next((tm.entity_owner(token, tm.phrase(token)) for token in tm.arguments(pred)
                                if token.dep_ in {"dobj", "obj"} and tm.LIMITATION_OBJECT.search(tm.phrase(token))), None)
            if other_issue is not None and other_issue.label in {tm.EXTERNAL, tm.PREVIOUS, tm.GENERAL}:
                owners[pred] = other_issue
                if "lexical" not in disabled:
                    features[pred].append("TM00_RESOLUTION_OF_OTHER_LIMIT")
        if owners[pred].inherited and "lexical" not in disabled:
            features[pred].append("NLP_EXTERNAL_DEPENDENCY_EFFECT")

    # A causal source clause can qualify if its governing clause states the impact on this study.
    for pred, owner in owners.items():
        if (features[pred] and pred.dep_ == "advcl" and owner.label in {tm.EXTERNAL, tm.GENERAL}
                and tm.CAUSAL.search(clauses[pred])):
            head = clause_head(pred.head)
            if (owners.get(head, tm.Ownership()).label == tm.CURRENT
                    and (features[head] or head.lemma_ in tm.IMPACT)):
                owners[pred] = tm.Ownership(tm.CURRENT, "TM00_INHERITED_LIMITATION", owner.argument, True)

    accepted, rejected, decisions = [], [], []
    summary = owners.get(span.root, tm.Ownership())
    role = tm.rhetorical_role(summary, span.root, text)
    for pred, signals in features.items():
        if not signals:
            continue
        owner, clause = owners[pred], clauses[pred]
        exclusions = []
        if "nlp_exclusions" not in disabled:
            parent_clause = clauses.get(clause_head(pred.head), "")
            independent = pred.dep_ == "conj" and any(
                child.dep_ in SUBJECT for child in pred.children
            ) and re.search(r"\b(?:but|whereas|yet)\b", clause + " " + parent_clause, re.I)
            if (FUTURE.search(clause) or pred.dep_ in {"xcomp", "ccomp"} and FUTURE.search(parent_clause)
                    or FUTURE_FRAME.search(text) and not independent):
                exclusions.append("NLP_FUTURE_ONLY")
            if pred.lemma_ in MITIGATION_PREDICATES | tm.RESOLUTION or re.match(r"^despite\b", clause, re.I):
                exclusions.append("NLP_MITIGATION_WITHOUT_LIMIT")
            if (pred.dep_ in {"advcl", "xcomp"} and pred.head.lemma_ in {"outperform", "improve", "enable", "allow"}
                    and set(signals) == {"NLP_RESTRICTED_SCOPE"}):
                exclusions.append("TM00_SOLUTION_SCOPE")
            if pred.dep_ in {"ccomp", "xcomp"} and pred.head.lemma_ in tm.REPORT and tm.NEGATED_REPORT.search(
                clauses.get(clause_head(pred.head), "")
            ):
                exclusions.append("TM00_UNASSERTED_REPORT")
        positive = owner.label == tm.CURRENT and not exclusions
        predicate_role = tm.rhetorical_role(owner, pred, clause)
        if predicate_role == "OWN" and tm.COMPARISON.search(text):
            predicate_role = "CONTRAST"
        rule_ids = list(dict.fromkeys([*signals, owner.rule, *exclusions]))
        decisions.append({
            "predicate": pred.text, "lemma": pred.lemma_,
            "sentence_offset": pred.idx - span.start_char - (len(span.text) - len(span.text.lstrip())),
            "ownership": owner.label, "argument": owner.argument, "rhetorical_role": predicate_role,
            "inherited": owner.inherited, "accepted": positive, "rule_ids": rule_ids,
        })
        if positive:
            if not accepted:
                summary, role = owner, predicate_role
            accepted.extend(rule_ids)
        else:
            rejected.extend(rule_ids)
    if not accepted and decisions:
        # A reporting clause can be OUR action and still describe someone else's limitation.
        informative = next((item for item in decisions if item["ownership"] != tm.UNKNOWN), decisions[0])
        summary = tm.Ownership(informative["ownership"], argument=informative["argument"])
        role = informative["rhetorical_role"]

    reasons = accepted or rejected
    if not accepted:
        if "source_exclusions" not in disabled:
            if introductory(span):
                reasons.append("K18_INTRODUCTION_ONLY")
            if CITATION.search(text):
                reasons.append("K18_CITATION_WITHOUT_OWN_LIMIT")
            if zone and enumerated and CONTRAST.search(text):
                reasons.append("K18_CONTRAST_IN_ENUMERATION")
        if not reasons:
            reasons.append("NLP_NO_CONCRETE_OWN_LIMIT")
    return bool(accepted), list(dict.fromkeys(([zone] if zone else []) + reasons)), summary, role, decisions


def recognize(pages, parser=None, *, disabled=(), entity_registry=None):
    """Return one binary decision per parsed sentence, with stable source locators."""
    disabled = frozenset(disabled)
    unknown = disabled.difference(GROUPS)
    if unknown:
        raise ValueError(f"Unknown L-b rule groups: {', '.join(sorted(unknown))}")
    document = pages if isinstance(pages, DocumentAnalysis) else DocumentAnalysis(None, pages, parser)
    for section, kind, rows in document.parsed_sections:
        zones = zone_rules(section, rows) if "zones" not in disabled else [None] * len(rows)
        enumerated = {row.paragraph_id for row in rows if ENUMERATION.search(row.span.text.strip())}
        previous = None
        prior_owner = None
        for row, zone in zip(rows, zones):
            if entity_registry is not None and kind != "references":
                entity_registry.observe(row, section)
            metadata = {}
            if "attribution" in disabled:
                positive, rules = (False, ("NLP_NONRESEARCH_SECTION",)) if kind == "references" else classify_baseline(
                    row, section, zone, previous, row.paragraph_id in enumerated, disabled
                )
            else:
                positive, rules, owner, role, predicates = (
                    (False, ["NLP_NONRESEARCH_SECTION"], tm.Ownership(), "TEXTUAL", [])
                    if kind == "references" else classify_attributed(
                        row, section, zone, previous, prior_owner, row.paragraph_id in enumerated, disabled
                    )
                )
                metadata = {"ownership": owner.label, "rhetorical_role": role, "predicate_attributions": predicates}
                prior_owner = tm.continuation_owner(row.span.root, owner) if "syntax" not in disabled else owner
                if prior_owner.label == tm.UNKNOWN:
                    prior_owner = None
            yield {
                "sentence_id": row.sentence_id,
                "section": section,
                "paragraph_id": row.paragraph_id,
                "text": row.raw_text,
                "spans": [vars(loc) for loc in row.sources],
                "label": "LIMITATION" if positive else "NON_LIMITATION",
                "rule_ids": list(rules),
                **metadata,
            }
            previous = row
