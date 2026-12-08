"""Canonical repository paths. All paths are derived from the repository root,
so scripts work regardless of the current working directory."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = REPO_ROOT / "config"
RUBRIC_DIR = CONFIG_DIR / "rubric"
POLICY_REGISTER_DIR = CONFIG_DIR / "policy_register"
POLICY_REGISTER_PATH = POLICY_REGISTER_DIR / "register.json"  # v1 (PoC draft)
POLICY_DOCUMENTS_PATH = POLICY_REGISTER_DIR / "documents.csv"
POLICY_REQUIREMENTS_PATH = POLICY_REGISTER_DIR / "requirements.csv"
PROMPTS_DIR = CONFIG_DIR / "prompts"
LLM_CONFIG_PATH = CONFIG_DIR / "llm.toml"  # versioned LLM evaluator settings (OpenRouter)
ENV_PATH = REPO_ROOT / ".env"  # local secrets (gitignored); template in .env.example

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # gitignored
XML_DIR = RAW_DIR / "xml"
PDF_DIR = RAW_DIR / "pdfs"
PARSED_DIR = DATA_DIR / "interim" / "parsed"  # gitignored
MANIFEST_DIR = DATA_DIR / "manifest"
MANIFEST_PATH = MANIFEST_DIR / "eligible_manifest.csv"
COUNTS_PATH = MANIFEST_DIR / "counts_by_year_track.json"
POLICY_SOURCES_DIR = DATA_DIR / "policy_sources"  # committed snapshots of policy documents
SAMPLES_DIR = DATA_DIR / "samples"
PDF_CHECKSUMS_DIR = SAMPLES_DIR / "pdf_checksums"  # committed download logs (sha256 per PDF)
ANNOTATIONS_DIR = DATA_DIR / "annotations"

RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"
PARSE_RESULTS_DIR = RESULTS_DIR / "parse"
EDA_DIR = RESULTS_DIR / "eda"
LEAKAGE_DIR = RESULTS_DIR / "leakage"
RUNTIME_DIR = RESULTS_DIR / "runtime"

DEFAULT_RUBRIC_VERSION = "2.0.0"


def rubric_path(version: str = DEFAULT_RUBRIC_VERSION) -> Path:
    return RUBRIC_DIR / f"rubric_v{version}.json"


def sample_path(split: str) -> Path:
    return SAMPLES_DIR / f"{split}.json"


def pdf_path_for(anthology_id: str) -> Path:
    """Deterministic local PDF location of a paper (independent of what a sample file recorded)."""
    return PDF_DIR / f"{anthology_id.replace('/', '_')}.pdf"


def to_repo_relative(path: Path) -> str:
    """Store paths inside data files relative to the repo root (portable across machines)."""
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def from_repo_relative(path: str) -> Path:
    return REPO_ROOT / path
