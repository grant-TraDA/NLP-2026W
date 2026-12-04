"""Misleader taxonomy shown to the models (M0, M2, M3).

Reuses the annotator guide from code/attackviz_hf/annot_common.py. Only the
name and the 'changes' text are shown to models: the 'stable' / 'ideas' fields
describe which questions stay answerable and would leak the relevance label.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "attackviz_hf"))
from annot_common import MISLEADER_GUIDE  # noqa: E402

# Missing from the annotator guide; written in the same style.
_EXTRA = {
    "inappropriate_item_order": dict(
        name="Inappropriate item order",
        changes="Categories (e.g. years) are placed in a non-natural order, so the visual sequence suggests a "
                "trend or ranking that the data does not have.",
    ),
}

MISLEADERS = {k: dict(name=v["name"], changes=v["changes"]) for k, v in {**MISLEADER_GUIDE, **_EXTRA}.items()}
IDS = sorted(MISLEADERS)
assert len(IDS) == 11, IDS


def description(mid):
    m = MISLEADERS[mid]
    return f"{m['name']}: {m['changes']}"


def menu():
    """Numbered list of identifiers + descriptions, used by M0 and M3."""
    return "\n".join(f"- {mid}: {description(mid)}" for mid in IDS)
