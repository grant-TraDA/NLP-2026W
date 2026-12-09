"""Predicate-level attribution inspired by Teufel and Moens (2000), §1.1 and §3.1."""
from dataclasses import dataclass
import re

from limitation_zones import CITATION

CURRENT = "CURRENT_WORK"
PREVIOUS = "PREVIOUS_AUTHOR_WORK"
EXTERNAL = "OTHER_WORK"
GENERAL = "FIELD_BACKGROUND"
UNKNOWN = "AMBIGUOUS"

ARTIFACT = (r"papers?|work|stud(?:y|ies)|research|approach(?:es)?|methods?|systems?|models?|"
            r"algorithms?|encoders?|decoders?|tokenizers?|embeddings?|datasets?|corpus|corpora|benchmarks?|"
            r"evaluations?|experiments?|analys(?:is|es)|frameworks?")
FIRST_PERSON = re.compile(r"\b(?:we|us|our|ours)\b", re.I)
CURRENT_MARKER = re.compile(rf"\b(?:this|present|current) (?:{ARTIFACT})\b|\b(?:here|in this paper)\b", re.I)
PRIOR = re.compile(
    r"\b(?:previous(?:ly)?|earlier|prior|formerly|originally|former|past)\b|\blast (?:paper|study|year)\b", re.I,
)
OUR_PRIOR = re.compile(
    rf"\bour\s+(?:previous|earlier|prior|former|original|past|last)\s+(?:{ARTIFACT})\b", re.I,
)
OTHER_MARKER = re.compile(
    rf"\b(?:previous|earlier|prior|related|published|other|competing|baseline)\s+(?:{ARTIFACT})\b|"
    r"\b(?:theirs|his|her|baselines?)\b", re.I,
)
FIELD_MARKER = re.compile(
    rf"\b(?:existing|traditional|conventional|most|many|all|typical|standard)\s+(?:{ARTIFACT})\b|"
    r"\b(?:the field|the literature|researchers|in general|a common problem)\b", re.I,
)
REFERENTIAL = re.compile(
    rf"^(?:it|this|that|they|these|those|their)(?:\b|$)|^the (?:{ARTIFACT})\b", re.I,
)
BACKGROUND_SECTION = re.compile(
    r"\b(?:related work|background|prior work|literature review|limitations? of (?!this\b|our\b))", re.I,
)
EXTERNAL_RESOURCE = re.compile(
    r"\b(?:pre[- ]?trained|off.the.shelf|third.party|external|public|source|original)\b", re.I,
)
RESEARCH_OBJECT = re.compile(
    rf"\b(?:{ARTIFACT}|results?|findings?|conclusions?|analysis|coverage|predictions?|training)\b", re.I,
)
SOURCE_ROLE = re.compile(r"\b(?:according to|as (?:reported|shown|argued|noted) by)\b", re.I)
LEADING_CITATION = re.compile(r"^\s*[A-Z][\w-]+(?:\s+et al\.?)?\s*\([12]\d{3}\w?\)")
AUTHOR_CUE = re.compile(r"\b(?:et al\.?|[A-Z][\w-]+\s*\([12]\d{3}\w?\))")
EMPIRICAL_ANCHOR = re.compile(r"\b(?:empirically|in our experiments|in our evaluation|in our results)\b", re.I)
RESULT_POINTER = re.compile(r"\b(?:tables?|fig(?:ures?|s?)\.?)\s+[A-Z]?\d+\b", re.I)
COMPARISON = re.compile(r"\b(?:unlike|in contrast to|compared (?:to|with)|whereas|than)\b", re.I)
CAUSAL = re.compile(r"\b(?:because|since|due to|owing to|as a result of)\b", re.I)
CONTRIBUTION = {"introduce", "propose", "present", "develop", "design", "construct", "build", "create"}
REPORT = {"show", "report", "find", "note", "observe", "claim", "argue", "suggest", "demonstrate",
          "indicate", "conclude", "document", "describe", "state", "expect", "anticipate"}
ADOPT = {"adopt", "use", "reuse", "derive", "base", "train", "fine-tune", "rely", "depend", "follow"}
IMPACT = {"limit", "restrict", "reduce", "hurt", "degrade", "bias", "affect", "prevent", "constrain",
          "undermine", "skew", "exclude", "inherit", "propagate", "cap", "compromise", "preclude"}
HARM = re.compile(r"\b(?:bias\w*|errors?|limited|limits?|nois\w*|lack\w*|lower|weakness\w*|"
                  r"drawbacks?|insufficient|restrict\w*|only|fail\w*|cannot|not|smaller)\b", re.I)
AFFIRMATIVE_IMPACT = IMPACT - {"affect", "exclude", "inherit", "propagate"}
RESOLUTION = {"address", "solve", "mitigate", "overcome", "circumvent", "alleviate", "resolve"}
NEGATED_REPORT = re.compile(r"\b(?:not|never|cannot|deny|reject|refute)\b|n['’]t\b", re.I)
LIMITATION_OBJECT = re.compile(r"\b(?:limitations?|drawbacks?|shortcomings?|weakness(?:es)?|problems?)\b", re.I)
SUBJECT = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
ARGUMENT = SUBJECT | {"dobj", "obj", "attr", "oprd", "pobj", "obl", "nmod"}
CLAUSAL = {"advcl", "ccomp", "xcomp", "relcl", "acl", "parataxis"}


@dataclass(frozen=True)
class Ownership:
    label: str = UNKNOWN
    rule: str = "TM00_UNRESOLVED"
    argument: str = ""
    inherited: bool = False


def phrase(token):
    """Keep nominal arguments local to their predicate, excluding embedded clauses."""
    def parts(head):
        yield head
        for child in head.children:
            if child.dep_ not in CLAUSAL | {"conj", "cc", "punct"}:
                yield from parts(child)

    return " ".join(item.text for item in sorted(parts(token), key=lambda item: item.i) if not item.is_space)


def arguments(pred):
    for child in pred.children:
        if child.dep_ in ARGUMENT:
            yield child
        elif child.dep_ in {"prep", "agent"} and child.lemma_ not in {"unlike", "than"}:
            yield from (obj for obj in child.children if obj.dep_ in ARGUMENT)


def entity_owner(token, text, *, cited=False):
    if OUR_PRIOR.search(text) or FIRST_PERSON.search(text) and PRIOR.search(text):
        return Ownership(PREVIOUS, "TM00_PREVIOUS_AUTHOR_AGENT", text)
    if FIRST_PERSON.search(text):
        return Ownership(CURRENT, "TM00_CURRENT_AGENT", text)
    if OTHER_MARKER.search(text) or CITATION.search(text):
        return Ownership(EXTERNAL, "TM00_OTHER_AGENT", text)
    if EXTERNAL_RESOURCE.search(text) and RESEARCH_OBJECT.search(text):
        return Ownership(EXTERNAL, "TM00_EXTERNAL_RESOURCE", text)
    if FIELD_MARKER.search(text) or token.tag_ in {"NNS", "NNPS"} and not any(
        child.dep_ in {"det", "poss"} or child.pos_ == "PROPN" for child in token.children
    ):
        return Ownership(GENERAL, "TM00_GENERAL_AGENT", text)
    if cited and (token.pos_ == "PROPN" or any(child.pos_ == "PROPN" for child in token.children)):
        return Ownership(EXTERNAL, "TM00_CITED_AGENT", text)
    return Ownership(argument=text)


def discourse_agent(pred, *, allow_history=True):
    """Find the agent at this predicate, or inherit a syntactically shared subject."""
    for node in (pred, *pred.ancestors):
        if node != pred and not allow_history:
            break
        if node.dep_ in {"relcl", "acl"} and node.head.pos_ in {"NOUN", "PROPN"}:
            subjects = [item for item in node.children if item.dep_ in SUBJECT]
            if not subjects or any(item.lemma_ in {"which", "who", "that"} for item in subjects):
                return node.head
        by_agents = [obj for child in node.children if child.dep_ == "agent"
                     for obj in child.children if obj.dep_ == "pobj"]
        if by_agents:
            return by_agents[0]
        subjects = [item for item in node.children if item.dep_ in SUBJECT]
        if subjects:
            return subjects[0]
        if node.dep_ not in {"conj", "xcomp", "advcl"} or node.head.lemma_ in REPORT:
            break
    return None


def local_citation(agent, span, text):
    # Numeric references were masked for parsing. Compare nearby original text at the same offsets.
    offset = span.start_char + len(span.text) - len(span.text.lstrip())
    right = max(item.idx + len(item) for item in agent.subtree) - offset
    tail = text[max(0, right):max(0, right) + 32]
    return bool(re.match(r"\s*(?:\[\d|\(?[12]\d{3}\b)", tail))


def resolve(pred, clause, span, text, section, prior, zone, *, context=True, source_exclusions=True):
    """Identify the owner of the constrained entity and any external dependency."""
    actor = discourse_agent(pred)
    owner = Ownership()
    if actor is not None:
        argument = phrase(actor)
        owner = entity_owner(actor, argument, cited=local_citation(actor, span, text))
        if owner.label == UNKNOWN and re.search(r"\b(?:from|by)\s+[A-Z]", argument) and CITATION.search(text):
            owner = Ownership(EXTERNAL, "TM00_CITED_AGENT", argument)
        if owner.label == CURRENT and PRIOR.search(clause) and not CURRENT_MARKER.search(clause):
            # A temporal marker must modify the action or its actor, not a comparison object.
            if any((child.dep_ == "advmod" and PRIOR.fullmatch(child.text))
                   or (child.dep_ == "prep" and child.lemma_ in {"in", "during"}
                       and OUR_PRIOR.search(phrase(child))) for child in pred.children):
                owner = Ownership(PREVIOUS, "TM00_PREVIOUS_AUTHOR_AGENT", argument)
    if owner.label == UNKNOWN and pred.dep_ == "ROOT" and LEADING_CITATION.search(text):
        owner = Ownership(EXTERNAL, "TM00_CITED_AGENT", owner.argument)

    entities = [(token, phrase(token)) for token in arguments(pred)]
    own_target = next((name for token, name in entities if (token.dep_ not in SUBJECT or token.dep_ == "nsubjpass")
                       and RESEARCH_OBJECT.search(name) and FIRST_PERSON.search(name)
                       and not OUR_PRIOR.search(name)), "")
    # In a relative effect clause, the source can be the agent of the predicate introducing the antecedent.
    enclosing_source = next((entity_owner(token, phrase(token)).label
                             for token in pred.head.head.children if token.dep_ in SUBJECT), UNKNOWN
                            ) if pred.dep_ == "relcl" else UNKNOWN
    external_source = (owner.label == EXTERNAL or enclosing_source == EXTERNAL
                       or pred.lemma_ in {"inherit", "propagate"} and any(
                           EXTERNAL_RESOURCE.search(name) or entity_owner(token, name).label == EXTERNAL
                           for token, name in entities if token.dep_ not in SUBJECT
                       ))
    marker = pred.lemma_ in IMPACT and not NEGATED_REPORT.search(clause)
    if marker and external_source and (own_target or owner.label == CURRENT) and (
        pred.lemma_ in AFFIRMATIVE_IMPACT or HARM.search(clause)
    ):
        return Ownership(CURRENT, "TM00_INHERITED_LIMITATION", own_target or owner.argument, True)

    if owner.label in {PREVIOUS, EXTERNAL, GENERAL}:
        return owner
    if owner.label == CURRENT:
        return owner

    # Nominal problem frames can name the affected artifact in an of/with/in argument.
    if actor is not None and actor.lemma_ in {"limitation", "drawback", "shortcoming", "weakness", "problem"}:
        for prep in actor.children:
            if prep.lemma_ in {"of", "with", "in"}:
                for obj in prep.children:
                    if obj.dep_ == "pobj":
                        candidate = entity_owner(obj, phrase(obj))
                        if candidate.label != UNKNOWN:
                            return candidate
    if SOURCE_ROLE.search(clause) and CITATION.search(clause):
        return Ownership(EXTERNAL, "TM00_CITED_REPORT", owner.argument)
    if actor is not None and CURRENT_MARKER.search(owner.argument) and (
        not REFERENTIAL.search(owner.argument) or CURRENT_MARKER.search(clause.replace(owner.argument, "", 1))
        or actor.lemma_ in {"paper", "work", "study", "research"}
    ):
        return Ownership(CURRENT, "TM00_CURRENT_STUDY", owner.argument)
    if own_target and pred.lemma_ in IMPACT:
        return Ownership(CURRENT, "TM00_CURRENT_AFFECTED_ARGUMENT", own_target)
    if actor is not None and actor.pos_ == "VERB" and EMPIRICAL_ANCHOR.search(text) and RESULT_POINTER.search(text):
        for reporter in pred.ancestors:
            if reporter.lemma_ in REPORT:
                speaker = discourse_agent(reporter)
                if speaker is not None and entity_owner(speaker, phrase(speaker)).label == CURRENT:
                    return Ownership(CURRENT, "TM00_CURRENT_EXPERIMENTAL_RESULT", owner.argument)
                break

    referential = bool(REFERENTIAL.search(owner.argument))
    if referential and actor is not None:
        before_actor = actor.idx - span.start_char - (len(span.text) - len(span.text.lstrip()))
        if AUTHOR_CUE.search(text[:max(0, before_actor)]):
            return Ownership(EXTERNAL, "TM00_CITED_AGENT", owner.argument)
    if referential and pred.dep_ == "conj" and actor is not None and actor.lemma_ in {"it", "this", "they"}:
        antecedent = discourse_agent(pred.head)
        if antecedent is not None:
            local = entity_owner(antecedent, phrase(antecedent))
            if local.label != UNKNOWN:
                return Ownership(local.label, "TM00_COORDINATED_REFERENCE", owner.argument)
    nominal_reference = actor is not None and actor.lemma_ in {"limitation", "drawback", "shortcoming", "weakness", "problem"}
    if context and prior is not None and (referential or nominal_reference):
        return Ownership(prior.label, "TM00_DISCOURSE_CONTINUATION", owner.argument, prior.inherited)
    if BACKGROUND_SECTION.search(section):
        return Ownership(GENERAL if FIELD_MARKER.search(clause) else UNKNOWN,
                         "TM00_BACKGROUND_SECTION", owner.argument)
    if zone and not referential and pred.dep_ != "relcl" and (
        not source_exclusions or not CITATION.search(text)
    ) and (actor is None or actor.pos_ != "PROPN" or re.search(r"\b(?:evaluation|training|data)\b", owner.argument, re.I)):
        return Ownership(CURRENT, "TM00_ZONE_DEFAULT", owner.argument)
    return owner


def continuation_owner(pred, owner):
    """Keep adopted resources distinct from the authors who use them."""
    if pred.lemma_ in ADOPT:
        for token in arguments(pred):
            if token.dep_ not in SUBJECT:
                target = entity_owner(token, phrase(token))
                if target.label in {EXTERNAL, PREVIOUS}:
                    return target
    return owner


def rhetorical_role(owner, pred, clause):
    if owner.inherited:
        return "BASIS"
    if re.search(r"\b(?:section|appendix)\b", clause, re.I) and pred.lemma_ in {"organize", "structure", "describe"}:
        return "TEXTUAL"
    if owner.label == CURRENT and (
        pred.lemma_ in CONTRIBUTION or re.search(r"\b(?:our goal|our aim|we aim|we seek)\b", clause, re.I)
    ):
        return "AIM"
    if (COMPARISON.search(clause) or owner.label == EXTERNAL and pred.lemma_ in RESOLUTION | IMPACT
            or pred.lemma_ in RESOLUTION and (OTHER_MARKER.search(clause) or FIELD_MARKER.search(clause))):
        return "CONTRAST"
    if pred.lemma_ in ADOPT and (CITATION.search(clause) or EXTERNAL_RESOURCE.search(clause)
                                or OTHER_MARKER.search(clause)):
        return "BASIS"
    return {CURRENT: "OWN", PREVIOUS: "OWN_PREVIOUS", EXTERNAL: "OTHER",
            GENERAL: "BACKGROUND", UNKNOWN: "UNCLEAR"}[owner.label]
