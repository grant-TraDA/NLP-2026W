from pathlib import Path

ROOT = Path(__file__).parent
COURSE_FILES_DIR = ROOT / "data" / "course_files"
QUESTIONS_FILE = ROOT / "data" / "questions" / "questions.json"
OUTPUT_DIR = ROOT / "outputs"

PAGE_MINIMUM_VIABLE_CHARS = 15

QUESTIONS_SCHEMA_VERSION = "1.0"
ANSWERABILITY_CLASSES = ("answerable", "partial", "unanswerable")
SPLITS = ("validation", "test")
EXPECTED_CLASS_COUNTS = {"answerable": 60, "partial": 30, "unanswerable": 30}
EXPECTED_SPLIT_COUNTS = {"validation": 40, "test": 80}

# ---------------------------------------------------------------------
# Retrieval pipeline (proposal section 4, textual configuration).
# Revision 6 of the Phase 1 feedback makes this configuration the
# primary experiment; the visual ColPali configuration is secondary.
# ---------------------------------------------------------------------

# Which corpus the pipeline indexes. "course_files" is the primary corpus
# of the proposal; "vidore_v3" is the documented public fallback used while
# the lecturer's written permission is outstanding. Keep the two separate in
# every analysis -- they are not pooled.
CORPUS = "vidore_v3"
CORPORA = ("course_files", "vidore_v3")

VIDORE_DIR = ROOT / "data" / "vidore_v3"
VIDORE_SUBSET = "computer_science"
VIDORE_QUERY_LANGUAGE = "english"  # ViDoRe spells languages out; see load_vidore_queries

# Passage construction. The proposal specifies "at most 256 tokens with a
# 32-token overlap"; here a token is one whitespace-delimited word, which is
# also the unit BM25 scores. State this unit in the report.
PASSAGE_MAX_TOKENS = 256
PASSAGE_OVERLAP_TOKENS = 32
PASSAGE_TOKEN_UNIT = "whitespace-word"

# Okapi BM25 with Lucene's non-negative IDF. CPU only.
BM25_K1 = 1.5
BM25_B = 0.75

# Every arm consumes the identical top-k units (proposal, Table 2 caption).
TOP_K = 5

# B1 classical baseline: abstains when the top retrieval score is below
# TAU_1, which is tuned on the validation split. None means never abstain,
# so the proof of concept reports B1 at full coverage.
B1_TAU = None

# B2 plain RAG control.
GENERATOR_MODEL = "Qwen/Qwen2.5-3B-Instruct"
GENERATOR_LOAD_4BIT = True
GENERATOR_MAX_NEW_TOKENS = 256
GENERATOR_TEMPERATURE = 0.3
GENERATOR_SEEDS = (0, 1, 2)
ABSTAIN_STRING = "The materials do not contain the answer."

# --- B2 generator backend --------------------------------------------
# "local" is the canonical path for the final report: D3 promises every
# experiment reruns on CPU plus one consumer GPU, and criterion 2.7 wants
# measured VRAM, which an API cannot give. "api" is in use while no GPU is
# free. The backend is irrelevant for the course corpus, where the data
# statement requires local execution regardless -- SENSITIVE_CORPORA
# enforces that in make_generator.
GENERATOR_BACKEND = "api"

# Corpora whose text may not be sent to an external model provider. The data
# statement commits to running the generator, reader and gates locally for
# the course files, and revision 8 of the Phase 1 feedback forbids an
# external LLM over course excerpts without written permission.
SENSITIVE_CORPORA = ("course_files",)

# G2 small reader. DeBERTa-v3-base fine-tuned on SQuAD 2.0 (184M); its own
# null-answer position is the no-answer candidate the proposal's "best-span
# minus no-answer margin" is defined against. CPU is fine -- this is the
# cheap gate, not the one that needs the GPU budget.
READER_MODEL = "deepset/deberta-v3-base-squad2"
READER_MAX_SEQ_LEN = 512
READER_MAX_ANSWER_LEN = 30  # tokens; the usual SQuAD 2.0 convention

# G3 self-judge labels and the prompt both live in src/judge.py; nothing
# configurable here yet because the proposal fixes them to B2's own model.

# GeneralQPP (src/general_qpp.py): a real fitted baseline, not just the
# published citation src/qpp_compare.py already carries. Cosine-similarity
# scaled, so it only runs on the cached visual retrievers (colpali,
# nemotron), never BM25. Fitted by scripts/train_general_qpp.py on the
# other six English ViDoRe V3 domains, computer_science held out entirely.
GENERAL_QPP_MODEL_PATH = ROOT / "data" / "general_qpp" / "model.pkl"
GENERAL_QPP_TAU = 0.5  # domain-neutral; see src/general_qpp.py

# The endpoint must serve Qwen2.5-3B-Instruct itself: G3 is defined as the
# same model judging its own evidence, so a different model or size breaks
# both arms and invalidates the cost and VRAM columns of Table 1.
#
# Checked on 2026-11-15: no hosted provider carries the 3B dense size.
# OpenRouter (467 models) offers only qwen/qwen-2.5-72b-instruct,
# qwen/qwen-2.5-coder-32b-instruct and qwen/qwen2.5-vl-72b-instruct; the HF
# router (133) and DeepInfra (178) are the same. Every apparent "3b" hit is
# an A3B model, meaning 3B *active* parameters inside a 30-80B mixture of
# experts, which is not the model the proposal specifies.
#
# So API_MODEL below cannot be served today. Either run the 3B locally (4-bit
# fits in 4 GB of VRAM, or use a free Colab T4), or change this to an
# available size and declare the change in the report.
API_BASE_URL = "https://openrouter.ai/api/v1"
API_MODEL = "Qwen/Qwen2.5-3B-Instruct"
API_KEY_ENV = "OPENROUTER_API_KEY"
API_TIMEOUT_S = 180
