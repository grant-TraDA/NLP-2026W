"""Diagnostic registry of scientific entities mentioned in adapted S1."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import re

from limitation_zones import CITATION

HEAD_TYPES = {
    "MODEL": "model encoder decoder classifier tokenizer parser regressor",
    "METHOD": "method approach algorithm technique pipeline framework procedure strategy architecture",
    "DATASET": "dataset corpus corpora benchmark treebank",
    "EXPERIMENT": "experiment evaluation ablation trial",
    "RESULT": "result finding observation outcome score accuracy",
    "TASK": "task objective subtask",
    "STUDY": "study work paper investigation research",
}
TYPES = {head: kind for kind, heads in HEAD_TYPES.items() for head in heads.split()}
EXTERNAL = re.compile(r"\b(?:external|third[- ]party|off[- ]the[- ]shelf|publicly available)\b", re.I)
PREVIOUS = re.compile(r"\b(?:previous|earlier|prior|former|past)\b", re.I)
FIRST_PERSON = {"i", "me", "we", "us", "our", "ours", "my"}
CREATE = {"introduce", "propose", "develop", "design", "construct", "build", "create", "release"}
ADOPT = {"use", "adopt", "reuse", "integrate", "incorporate", "combine", "employ"}
EVALUATE = {"evaluate", "test", "measure", "benchmark", "assess", "score", "validate"}
TRAIN = {"train", "fine-tune", "finetune", "pretrain"}
COMPARE = {"compare", "contrast"}
SUBJECT = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
NAME_SHAPE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-./][A-Za-z0-9]+)*")
NON_NAMES = {"english", "french", "german", "chinese", "spanish", "arabic", "section", "figure", "table",
             "appendix", "nlp", "pdf", "gpu", "gpus", "cpu", "results", "discussion"}
CITATION_SUFFIX = re.compile(r"^\s*(?:\[[0-9,; –-]+\]|\([^)]{0,70}\b(?:19|20)\d{2}[a-z]?\b[^)]*\))")
CITATION_PARENS = re.compile(r"\([^()]{0,160}\b(?:19|20)\d{2}[a-z]?\b[^()]{0,100}\)")
TOKEN_LINKS = {"compound", "amod", "flat", "nmod"}


@dataclass(frozen=True)
class Mention:
    sentence: object
    section: str
    phrase: object
    head: object
    start: int
    end: int
    kind: str
    alias: str


def normalize_name(name):
    return re.sub(r"\s*([-./])\s*", r"\1", " ".join(name.split()))


def token_is_name(token):
    surface = token.text
    if len(surface) < 2 or not NAME_SHAPE.fullmatch(surface) or surface.casefold() in NON_NAMES:
        return False
    if token.lemma_.casefold() in TYPES:
        return False
    return (token.pos_ == "PROPN" and not surface.islower()
            or surface.isupper() or any(char.isdigit() for char in surface)
            or any(char.isupper() for char in surface[1:]))


def alias_in(tokens):
    components = [token for token in tokens if not token.is_space]
    if not components or not all(token_is_name(token) for token in components):
        return ""
    return " ".join(token.text for token in components)


def bounds(chunk, offset):
    first, *rest = [token for token in chunk if not token.is_space]
    last = rest[-1] if rest else first
    return first.idx - offset, last.idx + len(last) - offset


def typed_mention(chunk, name_chunks, row, offset, cite_spans):
    head = chunk.root
    kind = TYPES.get(head.lemma_.casefold())
    if not kind or head.pos_ == "PRON":
        return None
    direct = [token for token in chunk if token.head == head and token.dep_ in TOKEN_LINKS and token_is_name(token)
              and not any(left <= token.idx - offset < right for left, right in cite_spans)]
    if direct:
        between = row.raw_text[direct[-1].idx + len(direct[-1]) - offset:head.idx - offset]
        # A table cell or citation author can be attached to a distant noun by the PDF parse.
        between = CITATION_PARENS.sub("", between)
        if re.search(r"[^\s-]", between):
            direct = []
    compound = alias_in(direct)
    aliases = [name_chunks[token.i] for token in head.children if token.dep_ == "appos" and token.i in name_chunks]
    if head.dep_ == "appos" and head.head.i in name_chunks:
        aliases.append(name_chunks[head.head.i])
    # Conflicting name cues are unsafe to merge. Keep the descriptive mention separately.
    names = {normalize_name(name): name for name in (compound, *aliases) if name}
    alias = next(iter(names.values())) if len(names) == 1 else ""
    return kind, alias


def owner_and_roles(head, phrase, kind, cited):
    own = any(token.lower_ in FIRST_PERSON and token.dep_ == "poss" and token.head == head for token in phrase)
    surface = " ".join(token.text for token in phrase if not token.is_space)
    prior = bool(PREVIOUS.search(surface))
    external = bool(EXTERNAL.search(surface))
    this_study = kind in {"STUDY", "EXPERIMENT", "RESULT"} and any(
        token.lower_ in {"this", "present", "current"} and token.head == head for token in phrase
    )
    anchor = head
    while anchor.dep_ in {"appos", "conj"} and anchor.head.pos_ in {"NOUN", "PROPN"}:
        anchor = anchor.head
    parent = anchor.head
    preposition = parent.lemma_ if parent.pos_ == "ADP" else ""
    predicate = parent.head if preposition else parent
    action = predicate.lemma_.lower()
    actors = [child for child in predicate.children if child.dep_ in SUBJECT]
    if not actors and predicate.dep_ == "conj":
        actors = [child for child in predicate.head.children if child.dep_ in SUBJECT]
    own_actor = any(actor.lower_ in FIRST_PERSON or any(
        token.lower_ in FIRST_PERSON and token.dep_ == "poss" and token.head == actor
        for token in actor.children
    ) for actor in actors)
    is_object = anchor.dep_ in {"obj", "dobj", "pobj", "obl", "attr"}
    created = own_actor and is_object and action in CREATE and not any(
        token.dep_ == "neg" or token.lower_ in {"will", "would", "could", "might", "may"}
        for token in predicate.children
    )
    if created:
        # Keep construction in an earlier study away from the current contribution.
        prior = prior or any(
            PREVIOUS.search(" ".join(part.text for part in token.subtree))
            for token in predicate.children if token.dep_ in {"advmod", "prep"} and token.lemma_ in {
                "in", "during", "previously", "earlier", "formerly"
            }
        )
    ownership_rules = []
    if (own or created or this_study) and prior:
        ownership_rules.append(("PREVIOUS_AUTHOR_WORK", "ENT_PREVIOUS_OWN_WORK"))
    elif own or created or this_study:
        ownership_rules.append(("CURRENT_WORK", "ENT_OWN_POSSESSIVE" if own else
                                "ENT_AUTHOR_CREATION" if created else "ENT_CURRENT_STUDY"))
    if external or (cited and not (own or created or this_study)):
        ownership_rules.append(("OTHER_WORK", "ENT_EXTERNAL_MODIFIER" if external else "ENT_ADJACENT_CITATION"))
    roles = []
    if created and not prior:
        roles.append(("CONTRIBUTION", "ENT_ROLE_AUTHOR_CONTRIBUTION"))
    if own_actor and is_object:
        if action in EVALUATE and kind == "DATASET" and preposition in {"on", "with", "using", "against"}:
            roles.append(("EVALUATION_RESOURCE", "ENT_ROLE_EVALUATION_DATA"))
        if action in TRAIN and kind == "DATASET" and preposition in {"on", "with", "using"}:
            roles.append(("TRAINING_RESOURCE", "ENT_ROLE_TRAINING_DATA"))
        if action in ADOPT and kind in {"MODEL", "METHOD"}:
            roles.append(("COMPONENT", "ENT_ROLE_AUTHOR_COMPONENT"))
        if (action in COMPARE | EVALUATE and preposition in {"against", "with"}
                and kind in {"MODEL", "METHOD"}):
            roles.append(("COMPARATOR", "ENT_ROLE_COMPARISON"))
    return ownership_rules, roles


class EntityRegistry:
    def __init__(self, paper_id):
        self.paper_id = paper_id
        self.sentences = []

    def observe(self, row, section):
        self.sentences.append((row, section))

    def export(self):
        mentions = []
        aliases = defaultdict(set)
        sentence_chunks = []
        for row, section in self.sentences:
            chunks = list(row.span.noun_chunks)
            offset = row.parse_start
            cite_spans = [match.span() for match in CITATION_PARENS.finditer(row.raw_text)]
            names = {chunk.root.i: name for chunk in chunks if (name := alias_in(chunk))
                     and not any(left <= chunk.root.idx - offset < right for left, right in cite_spans)}
            sentence_chunks.append((row, section, chunks, names))
            for chunk in chunks:
                typed = typed_mention(chunk, names, row, offset, cite_spans)
                if typed is None:
                    continue
                kind, alias = typed
                # Include an attached name in the original span when it is contiguous.
                start, end = bounds(chunk, offset)
                for other in chunks:
                    if alias and names.get(other.root.i) == alias and (
                        other.root.dep_ == "appos" and other.root.head == chunk.root
                        or chunk.root.dep_ == "appos" and chunk.root.head == other.root
                    ):
                        name_start, name_end = bounds(other, offset)
                        start = min(start, name_start)
                        end = max(end, name_end)
                if not 0 <= start < end <= len(row.raw_text):
                    continue
                if alias:
                    aliases[normalize_name(alias)].add(kind)
                mentions.append(Mention(row, section, chunk, chunk.root, start, end, kind, alias))
        spans_by_sentence = defaultdict(list)
        for mention in mentions:
            spans_by_sentence[mention.sentence.sentence_id].append((mention.start, mention.end))
        for row, section, chunks, names in sentence_chunks:
            offset = row.parse_start
            occupied = spans_by_sentence[row.sentence_id]
            for chunk in chunks:
                alias = names.get(chunk.root.i, "")
                kinds = aliases.get(normalize_name(alias))
                if not kinds or len(kinds) != 1:
                    continue
                start, end = bounds(chunk, offset)
                if not 0 <= start < end <= len(row.raw_text):
                    continue
                if any(start < right and end > left for left, right in occupied):
                    continue
                mentions.append(Mention(row, section, chunk, chunk.root, start, end, next(iter(kinds)), alias))

        entities = {}
        for item in sorted(mentions, key=lambda mention: (
            mention.sentence.sources[0].page, mention.sentence.sources[0].start, mention.start, mention.kind
        )):
            row = item.sentence
            spans = [vars(part) for part in row.pdf_spans(item.start, item.end)]
            locator = f"{row.sentence_id}:{item.start}-{item.end}"
            key = (item.kind, normalize_name(item.alias) if item.alias else locator)
            entity = entities.get(key)
            if entity is None:
                identifier = hashlib.sha256("\0".join((self.paper_id, *key)).encode()).hexdigest()[:20]
                entity = {
                    "entity_id": f"ent-{identifier}",
                    "canonical_name": item.alias or " ".join(row.raw_text[item.start:item.end].split()),
                    "type": item.kind,
                    "identity_rule": "ENT_EXACT_TYPED_NAME" if item.alias else "ENT_LOCAL_NOMINAL",
                    "roles": [],
                    "mentions": [],
                }
                entities[key] = entity
            text = row.raw_text[item.start:item.end]
            cited = bool(CITATION.search(text) or CITATION_SUFFIX.match(row.raw_text[item.end:]))
            owners, roles = owner_and_roles(item.head, item.phrase, item.kind, cited)
            entity["mentions"].append({
                "text": text, "sentence_id": row.sentence_id, "section": item.section,
                "sentence_start": item.start, "sentence_end": item.end, "spans": spans,
                "ownership_candidates": sorted({owner for owner, _ in owners}),
                "roles": sorted({role for role, _ in roles}),
                "rule_ids": ["ENT_NOUN_PHRASE", *(rule for _, rule in (*owners, *roles))],
            })
        for entity in entities.values():
            owners = {owner for mention in entity["mentions"] for owner in mention["ownership_candidates"]}
            entity["ownership"] = next(iter(owners)) if len(owners) == 1 else "AMBIGUOUS"
            entity["ownership_conflict"] = len(owners) > 1
            entity["roles"] = sorted({role for mention in entity["mentions"] for role in mention["roles"]})
        return {"schema_version": 1, "entity_count": len(entities), "mention_count": len(mentions),
                "entities": list(entities.values())}
