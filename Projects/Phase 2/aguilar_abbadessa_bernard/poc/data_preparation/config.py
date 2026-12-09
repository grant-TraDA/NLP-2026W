"""Static configuration: editions, volumes, paths, defaults."""
from pathlib import Path

# config.py -> data_preparation -> poc -> repository root
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
XML_DIR = DATA / "anthology_xml"
PDF_DIR = DATA / "pdfs"
TEXT_DIR = DATA / "text"
OUT_DIR = ROOT / "outputs"

# Pinned commit of github.com/acl-org/acl-anthology (2026-11-17) so the population,
# and therefore the seeded sample, never changes when the Anthology is updated.
ANTHOLOGY_COMMIT = "bb81fba00c1750659c823fa4eb0633d15bb98c56"
ANTHOLOGY_XML_URL = ("https://raw.githubusercontent.com/acl-org/acl-anthology/"
                     + ANTHOLOGY_COMMIT + "/data/xml/{name}.xml")
ANTHOLOGY_PDF_URL = "https://aclanthology.org/{anthology_id}.pdf"
USER_AGENT = "reporting-compliance-poc/0.1 (academic course project)"

# NAACL editions 2020-2026 verified on the ACL Anthology (2026-11-17):
# no NAACL in 2020, 2023 or 2026; NAACL 2021 has no Findings volume.
# year -> {track: [(xml file, volume id), ...]}
EDITIONS = {
    2021: {"main": [("2021.naacl", "main")], "findings": []},
    2022: {"main": [("2022.naacl", "main")], "findings": [("2022.findings", "naacl")]},
    2024: {"main": [("2024.naacl", "long"), ("2024.naacl", "short")],
           "findings": [("2024.findings", "naacl")]},
    2025: {"main": [("2025.naacl", "long"), ("2025.naacl", "short")],
           "findings": [("2025.findings", "naacl")]},
}

DIMENSIONS = ["limitations", "ethics", "code", "compute", "checklist"]
DIM_LABELS = {
    "limitations": "Limitations section",
    "ethics": "Ethics / Broader Impact",
    "code": "Code / data link",
    "compute": "Compute budget",
    "checklist": "Responsible NLP Checklist",
}

DEFAULT_SEED = 42
DEFAULT_N_PER_EDITION = 30
